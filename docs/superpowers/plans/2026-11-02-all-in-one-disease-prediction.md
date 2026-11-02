# All-in-One Disease Prediction — Completion Plan

> **For agentic workers:** implement task-by-task; each task ends with an independently testable deliverable.

**Goal:** Turn the existing data/architecture skeleton into a complete, runnable system: trained router + 4 specialist CNNs, evaluation reports, FastAPI inference service, and a browser UI.

**Architecture:** Router CNN (52×52) identifies organ → the matching specialist CNN (224×224) predicts disease class. Training uses the on-disk manifest splits in `~/dp-data/splits`. Inference and API run in the WSL venv; the UI is static and served by FastAPI.

**Tech Stack:** Python 3.12, TensorFlow 2.21 / Keras 3, FastAPI, SQLAlchemy + SQLite, Pillow, scikit-learn, vanilla HTML/CSS/JS.

**Spec:** paper description encoded in `backend/app/config.py` and `backend/app/architectures.py` (Sections 3.2–3.8).

## Global Constraints
- No transfer learning; every net trained from scratch (architecture docstring).
- Router input 52×52, specialists 224×224, RGB.
- Class index order comes from `config.DISEASES[...]["classes"]` — never from `sorted()` folder names.
- Brain class order is `glioma, meningioma, pituitary, notumor` (current config is authoritative).
- Artefacts: `backend/models/<name>.h5` + `<name>_metrics.json` (existing `config.model_path`).
- Data root is `~/dp-data` in WSL; never write training artefacts under `/mnt/c` during training.

## Review Focus
| Risk | Expected behavior | Owning task |
|---|---|---|
| Folder-name sort ≠ config class order | predictions map to the right disease | 1, 4 |
| Kidney partial dataset | download completes before splits; rerun is idempotent | 8 |
| Uploads that are not images / huge files | 400 with a clear message, no crash | 5 |
| Model missing at request time | 503-style JSON error naming the missing model, not a 500 traceback | 5 |
| Class imbalance (chest 1.6k vs 4.3k) | balanced training via class weights; metrics reported per class | 2, 3 |

---

### Task 1: Config and label-order contract
**Files:** Modify `backend/app/config.py`; create `backend/app/__init__.py`, `backend/training/__init__.py`, `backend/tests/test_labels.py`.
**Produces:** `CLASS_ORDER: dict[str, list[str]]`, `SPLIT_DIR`, `label_index(model, class_name) -> int`, `label_names(model) -> list[str]`.
- [ ] Add `SPLIT_DIR = DATA_DIR / "splits"`, `CLASS_ORDER` derived from `DISEASES` plus `ORGANS` for the router.
- [ ] `label_index` raises `KeyError` on unknown class; `label_names` returns the ordered list.
- [ ] Test asserts brain order is `["glioma","meningioma","pituitary","notumor"]` and that `label_index("brain_tumor","pituitary") == 2`.
- [ ] Run `python -m pytest backend/tests -q` from repo root (tests use only stdlib + config; skip TF import).
- [ ] Commit.

### Task 2: Manifest dataset + training CLI
**Files:** Create `backend/training/data.py`, `backend/training/train.py`.
**Interfaces:** `load_manifest(model_name) -> dict[split, list[(path, label)]]`; `make_dataset(records, input_size, batch_size, training) -> tf.data.Dataset`; `train_model(name, epochs, batch_size, fine) -> dict`.
- [ ] `load_manifest` reads `splits/<organ>.json` for specialists (class → split → paths) and `splits/router.json` (organ → paths) for the router, mapping labels through `label_index`.
- [ ] `make_dataset` decodes JPEG, resizes, applies augmentation only when `training` (flip, ±5% rotation, 10% zoom, contrast), batches and prefetches.
- [ ] `train_model` builds from `architectures.BUILDERS`, computes balanced class weights from train counts, uses Adam 1e-3, ModelCheckpoint(`val_accuracy`), EarlyStopping(patience=6), ReduceLROnPlateau(0.5, patience=2), CSVLogger, mixed precision on GPU, saves `.h5` and metrics JSON with history + best val accuracy.
- [ ] CLI: `python -m training.train --model brain_tumor --epochs 20 --batch-size 32`.
- [ ] Smoke test with `--epochs 1 --limit 64` writes a loadable `.h5`.
- [ ] Commit.

### Task 3: Evaluation
**Files:** Create `backend/training/evaluate.py`.
**Produces:** `evaluate_model(name) -> dict` and `models/<name>_metrics.json` augmented with test accuracy, per-class precision/recall/F1, confusion matrix, and `models/<name>_confusion.png`.
- [ ] Load model + test split, predict, compute `classification_report`/`confusion_matrix`, save JSON + PNG.
- [ ] CLI `python -m training.evaluate --model router` (default: all present models).
- [ ] Verify metrics JSON has `test_accuracy` and `confusion_matrix`.
- [ ] Commit.

### Task 4: Inference engine
**Files:** Create `backend/app/inference.py`, `backend/tests/test_inference.py`.
**Produces:** `Engine` singleton with `status() -> dict`, `predict(image_bytes, organ="auto") -> dict`.
- [ ] Lazy-load models from `config.model_path`; `status` reports per-model present/loaded/size.
- [ ] Preprocess with Pillow: EXIF transpose, RGB, pad-to-square, LANCZOS resize; router at 52, specialist at 224.
- [ ] Auto path: router softmax → organ; return `organ`, `organ_confidence`, `routing` (all organ probs), `model`, `prediction`, `confidence`, `probabilities` (class-ordered), `healthy` flag, `timings_ms`.
- [ ] Forced organ skips the router and still returns routing=null.
- [ ] Test builds the model graph only if TF present, else skips; verifies response keys and class-order alignment using a fake probability vector.
- [ ] Commit.

### Task 5: Persistence + API
**Files:** Create `backend/app/db.py`, `backend/app/routers/{__init__,predict,history,meta}.py`, `backend/app/main.py`; modify config for DB path.
**Interfaces:** `POST /api/predict` (multipart `file`, form `organ`), `GET /api/history?limit=`, `DELETE /api/history`, `GET /api/history/{id}/image`, `GET /api/models`, `GET /api/datasets`, `GET /api/health`.
- [ ] SQLAlchemy `Prediction` table: id, created_at, filename, organ, model, prediction, confidence, probabilities JSON, image BLOB, mime.
- [ ] Validate upload: non-empty, ≤10 MB, decodable by Pillow → 400 otherwise.
- [ ] Missing model → HTTP 503 with `{"detail": "model not trained: <name>"}`.
- [ ] Serve `frontend/` at `/` via StaticFiles and enable CORS.
- [ ] Verify with `TestClient` (mock engine output) that predict persists and history returns it.
- [ ] Commit.

### Task 6: Frontend
**Files:** Create `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`.
- [ ] Dark clinical dashboard: header, drag-and-drop upload with preview, auto/forced organ picker, analysis button, result panel (organ, disease, confidence ring, probability bars), model status grid, history list with thumbnails and delete.
- [ ] Fully responsive; keyboard-accessible dropzone; loading + error states.
- [ ] Verify against a running API in the browser (or via fetch smoke test + screenshot).
- [ ] Commit.

### Task 7: Scripts and docs
**Files:** Create `backend/requirements.txt`, `README.md`, `scripts/train_all.sh`, `scripts/eval_all.sh`, `scripts/serve.sh`; update `.gitignore`.
- [ ] `train_all.sh` trains router then specialists in order, logs per model to `logs/`.
- [ ] README: setup, data, training, evaluation, serving, API examples, project structure, results table.
- [ ] Verify each script passes `bash -n`.
- [ ] Commit.

### Task 8: Run data pipeline
- [ ] Wait for kidney download to complete; verify `_counts.json` and ~12.4k images.
- [ ] Run `python -m training.split`; verify `splits/*.json` and per-class counts, router ≈ 2,500/organ from train only.
- [ ] Commit manifests? No — data stays in `~/dp-data`; only scripts are committed.

### Task 9: Train and evaluate all five models
- [ ] Run `scripts/train_all.sh` in the background with GPU; monitor logs.
- [ ] Then `scripts/eval_all.sh`; collect accuracy/F1 into README results table.
- [ ] Sanity-check predictions on one held-out image per organ.

### Task 10: End-to-end verification
- [ ] Start `uvicorn app.main:app` from `backend`; `GET /api/health` returns 5 models ready.
- [ ] Upload one test image per organ via `curl`; confirm routed organ matches and confidence is plausible.
- [ ] Open UI, run one analysis, confirm history persists after reload.
- [ ] Update README status + final commit.
