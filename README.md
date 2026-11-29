# All-in-One Disease Prediction using a Custom CNN

A single imaging pipeline that **routes any scan to the right specialist model** and predicts pathology — five convolutional networks trained from scratch on public data.

```
                    ┌──────────────────┐
   image ─────────► │  Router CNN      │  52×52, 4-way softmax
                    │  brain/bone/     │
                    │  chest/kidney    │
                    └────────┬─────────┘
                             │ organ
             ┌───────────────┼────────────────┬────────────────┐
             ▼               ▼                ▼                ▼
      ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐
      │ Brain MRI  │  │ Bone X-ray │  │ Chest X-ray│  │ Kidney CT  │
      │ 4 classes  │  │ 2 classes  │  │ 2 classes  │  │ 4 classes  │
      └────────────┘  └────────────┘  └────────────┘  └────────────┘
           224×224         224×224         224×224         224×224
```

| Model | Organ | Modality | Classes |
|---|---|---|---|
| `router` | — | any | brain, bone, chest, kidney |
| `brain_tumor` | Brain | MRI | glioma, meningioma, pituitary, notumor |
| `bone_fracture` | Bone | X-ray | fractured, not_fractured |
| `pneumonia` | Chest | X-ray | normal, pneumonia |
| `kidney_disease` | Kidney | CT | Cyst, Normal, Stone, Tumor |

The router sees a low-resolution image because organ identity is a global shape cue. Specialists see 224×224 because pathology is fine-grained (hairline fracture, lung opacity, kidney stone). No pretrained weights are used.

## Project layout

```
backend/
  app/
    config.py          routing tables, class order, paths (single source of truth)
    architectures.py   router + specialist CNN definitions
    inference.py       router → specialist pipeline, lazy model loading
    db.py              SQLAlchemy model + SQLite session
    main.py            FastAPI app + static frontend mount
    routers/           predict, history, metadata endpoints
  training/
    download.py        HuggingFace parquet → class folders
    split.py           stratified 80/10/10 manifests + balanced router pool
    data.py            manifest → tf.data pipeline, class weights
    train.py           training CLI (checkpoints, early stopping)
    evaluate.py        test metrics + confusion matrix
  models/              trained .h5 + metrics (generated)
  tests/               label-order and inference tests
frontend/              static console (no build step)
scripts/               WSL env, downloads, training, evaluation, serve
docs/                  implementation plan
```

## Setup (WSL2 recommended)

TensorFlow + CUDA is far easier inside WSL2. The venv lives on ext4, not `/mnt/c`.

```bash
# inside WSL
cd /mnt/c/Users/<you>/disease-prediction
bash scripts/setup_python.sh          # uv + python 3.12 + .venv
bash scripts/install_stack.sh         # tensorflow[and-cuda] + API stack
bash scripts/verify_env.sh            # prints TF version, GPU, packages
```

`scripts/env.sh` exports `DP_DATA=$HOME/dp-data` and the CUDA library paths. Source it in every new shell:

```bash
source scripts/env.sh
```

### Windows (no WSL, CPU inference)

The trained models are included, so serving needs no dataset and no GPU. Install
**Python 3.13** (TensorFlow 2.21 supports 3.10-3.13), then double-click:

1. `setup_windows.bat` - creates `backend\.venv` and installs `backend\requirements.txt`
2. `start_windows.bat` - serves on http://localhost:8000 and opens the browser

Or manually, from the project root:

```powershell
cd backend
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`.venv\Scripts\activate` only works **after** the venv has been created; running it
in a fresh checkout fails with "module '.venv' could not be loaded". Always start
the server from `backend\` so the `app` package is importable.

## Data

```bash
bash scripts/run_download.sh                       # all four organs
bash scripts/run_download.sh kidney                # one organ
python -m training.split                           # after downloads
```

Datasets (public, no auth): `Hemg/Brain-Tumor-MRI-Dataset`, `Hemg/bone-fracture-detection`, `mmenendez/pneumonia_x_ray`, `mhmad240/kidney-ct-classification`.

Images are square-padded and stored at 256×256 under `~/dp-data/raw/<organ>/<class>/`. The splitter keeps a held-out test set and builds the router's training pool from **train-only** images so the router is never scored on data it memorised.

> A completed organ writes `_counts.json`. If the file is missing, the download was interrupted — re-running that organ clears the partial tree and starts it again.

## Training

```bash
bash scripts/train_all.sh                    # router + all specialists
bash scripts/train_all.sh brain_tumor        # one model
DP_EPOCHS=25 FORCE=1 bash scripts/train_all.sh
```

Each run writes `models/<name>.h5` (best validation accuracy), `models/<name>_history.json`, and `logs/<name>.csv`. Early stopping, LR reduction, class weights (chest is 2.7:1 imbalanced), and a fixed seed are applied.

Per-model settings: Adam `1e-3`, sparse categorical cross-entropy, dropout before the softmax head, batch 32, mixed input sizes 52/224.

## Evaluation

```bash
bash scripts/eval_all.sh
```

Writes `test_accuracy`, macro/weighted F1, per-class precision/recall/F1, and a confusion-matrix PNG (`models/<name>_confusion.png`) into `models/<name>_metrics.json`.

## Serving

```bash
bash scripts/serve.sh        # http://localhost:8000
```

From Windows the same venv can be reached through `wsl`; the frontend is served by FastAPI at `/`. API docs live at `/docs`.

### Deployment (Vercel + Docker backend)

Vercel serverless functions have a 250 MB unzipped bundle limit, which cannot fit `tensorflow==2.21.0` and the five `.h5` models. Instead:

1. **Backend (Container host)** — deploy the included `Dockerfile` (Render, Railway, Fly.io, Google Cloud Run, or Hugging Face Spaces). It serves both the FastAPI API and the static UI on `$PORT` (default `8000`).
2. **Frontend (Vercel)** — `vercel.json` serves `frontend/` as a static site. Once your backend container is live, add a `rewrites` rule in `vercel.json` so `/api/*` proxies to it and re-run `vercel --prod`:

```json
"rewrites": [
  { "source": "/api/(.*)", "destination": "https://your-backend-host.example.com/api/$1" }
]
```

![Diagnostic console showing an auto-routed kidney CT analysis](docs/screenshot-latest.png)

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | multipart `file` + form `organ` (`auto` or an organ) |
| `GET` | `/api/models` | readiness, classes, accuracy for every model |
| `GET` | `/api/datasets` | image counts per organ/class/split |
| `GET` | `/api/history` | recent predictions (with image URLs) |
| `GET` | `/api/history/stats` | totals by organ, healthy vs flagged |
| `DELETE` | `/api/history` | clear history |
| `GET` | `/api/health` | liveness + trained-model count |

```bash
curl -F "file=@scan.jpg" -F "organ=auto" http://localhost:8000/api/predict
```

Example response (abridged):

```json
{
  "organ": "chest",
  "model": "pneumonia",
  "prediction": "pneumonia",
  "prediction_label": "Pneumonia Detected",
  "confidence": 0.94,
  "healthy": false,
  "probabilities": [
    {"class": "pneumonia", "label": "Pneumonia Detected", "probability": 0.94},
    {"class": "normal", "label": "No Pneumonia Detected", "probability": 0.06}
  ],
  "routing": {"organ": "chest", "confidence": 0.98, "probabilities": ["…"]},
  "timings_ms": {"router": 41.2, "specialist": 96.7, "total": 138.4}
}
```

## Tests

```bash
bash scripts/run_tests.sh      # no pytest dependency required
```

Covers the class-order contract, router/specialist coverage, image padding, forced vs auto routing, and rejection of non-image uploads.

## Measured results

Held-out test split (never seen during training), this machine, RTX 4050 Laptop 6 GB:

| Model | Classes | Test acc | Macro F1 | Best val acc | Epochs | Params |
|---|---|---:|---:|---:|---:|---:|
| `router` | 4 | 0.988 | 0.987 | 0.992 | 20 | 0.08 M |
| `brain_tumor` | 4 | 0.843 | 0.835 | 0.853 | 17 | 1.31 M |
| `bone_fracture` | 2 | 0.952 | 0.951 | 0.947 | 22 | 1.31 M |
| `pneumonia` | 2 | 0.930 | 0.912 | 0.923 | 15 | 0.32 M |
| `kidney_disease` | 4 | 0.846 | 0.819 | 0.824 | 14 | 1.31 M |

End-to-end routing check on 40 random held-out images per organ (real router → specialist calls):

| Organ | Routing accuracy | Specialist accuracy |
|---|---:|---:|
| brain | 97.5% | 85.0% |
| bone | 97.5% | 95.0% |
| chest | 100.0% | 97.5% |
| kidney | 100.0% | 90.0% |

Per-class numbers and confusion matrices are in `models/<name>_metrics.json` and `models/<name>_confusion.png`; `docs/RESULTS.md` is regenerated by `python scripts/report.py --write`.

The weakest classes are brain **meningioma** (6/10 in the sampled check) and kidney **Cyst** (7/10); kidney stone recall rose to 10/10 with the deeper net, though its precision is only 0.50 on the full test split (many stones are predicted where none exist). These are the first candidates for higher input resolution or targeted augmentation.

## Design notes

- **Class order is fixed in `config.CLASS_ORDER`.** Folder names are looked up in that list, never sorted independently — alphabetical sorting would place `notumor` before `pituitary` and silently swap brain labels.
- **Global pooling replaces flatten in the dense head.** Flattening 14×14×256 produced a 25.7 M-parameter first dense layer that collapsed to chance (val 0.25) on this dataset size. The conv/dense/softmax structure from the paper is unchanged at 1.3 M parameters.
- **Persisted history** stores the uploaded image, so the UI can recall a past analysis after a restart.
- **Model loading is lazy** and cached; the API stays up while models are missing and returns `503` naming the model that needs training.
- **Limits:** 10 MB uploads, decoded with Pillow; non-image payloads are rejected before inference.

## Status

Trained on the public datasets above; see `models/*_metrics.json` for the exact numbers produced by this machine. Research prototype — **not a medical device**.
