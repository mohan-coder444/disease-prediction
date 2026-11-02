"""
Download the four public medical imaging datasets used by the paper and
explode them into class folders on disk.

Sources (HuggingFace Hub, public, no auth):
  brain  Hemg/Brain-Tumor-MRI-Dataset          7023  4-class MRI
  bone   Hemg/bone-fracture-detection          8863  2-class X-ray
  chest  mmenendezg/pneumonia_x_ray            5856  2-class X-ray
  kidney mhmad240/kidney-ct-classification    ~12.4k  4-class CT

Each dataset is read straight from its parquet shards so we never pay for
the `datasets` library's arrow cache, which would double our disk usage.

Output layout (on WSL ext4, not /mnt/c, for fast random IO during training):

    $DP_DATA/raw/<organ>/<class>/<idx>.jpg
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

DATA = Path(os.environ.get("DP_DATA", Path.home() / "dp-data"))
RAW = DATA / "raw"

Image.MAX_IMAGE_PIXELS = None

# Resize on ingest. The paper trains specialists at 224x224 and the router at
# 52x52 (Sections 3.6 / 4.4). Storing at 256 keeps headroom for the resize
# while cutting the extracted size roughly 10x versus full-resolution PNG.
STORE_SIZE = 256

DATASETS = {
    "brain": {
        "repo": "Hemg/Brain-Tumor-MRI-Dataset",
        "label_col": "label",
        "id_col": None,
        # canonical order -> our class folder names
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
    },
    "bone": {
        "repo": "Hemg/bone-fracture-detection",
        "label_col": "label",
        "id_col": None,
        "classes": ["fractured", "not_fractured"],
    },
    "chest": {
        "repo": "mmenendezg/pneumonia_x_ray",
        "label_col": "label",
        "id_col": None,
        "classes": ["normal", "pneumonia"],
    },
    "kidney": {
        "repo": "mhmad240/kidney-ct-classification",
        "label_col": "label",
        "id_col": None,
        "classes": ["Cyst", "Normal", "Stone", "Tumor"],
    },
}


def list_shards(repo: str) -> list[str]:
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".parquet"))


def save_image(img_bytes: bytes, dest: Path) -> None:
    try:
        im = Image.open(io.BytesIO(img_bytes))
    except Exception as exc:  # corrupt rows exist in these public dumps
        print(f"    ! undecodable image: {exc}", flush=True)
        return
    im = im.convert("RGB")
    # Pad to square before resizing so aspect ratio is never distorted.
    w, h = im.size
    if w != h:
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        im = canvas
    im = im.resize((STORE_SIZE, STORE_SIZE), Image.LANCZOS)
    im.save(dest, "JPEG", quality=92)


def process(organ: str) -> dict:
    cfg = DATASETS[organ]
    repo = cfg["repo"]
    out_root = RAW / organ
    done_marker = out_root / "_counts.json"
    if done_marker.exists():
        print(f"[{organ}] already complete, skipping", flush=True)
        return json.loads(done_marker.read_text())

    # A previous run may have died mid-organ and left a partial tree behind.
    # Clear it so per-class counts always reflect a full pass.
    if out_root.exists():
        print(f"[{organ}] found partial run, clearing {out_root}", flush=True)
        shutil.rmtree(out_root)

    for c in cfg["classes"]:
        (out_root / c).mkdir(parents=True, exist_ok=True)

    print(f"[{organ}] {repo}", flush=True)
    t0 = time.time()
    counts = {c: 0 for c in cfg["classes"]}
    skipped = 0
    # Monotonic row counter gives every image a unique, stable filename.
    # Deriving the name from a column instead collides across rows and
    # silently overwrites images.
    row = 0

    for si, shard in enumerate(list_shards(repo)):
        path = hf_hub_download(repo, shard, repo_type="dataset")
        pf = pq.ParquetFile(path)
        lbl = cfg["label_col"]

        for batch in pf.iter_batches(batch_size=64):
            cols = batch.to_pydict()
            imgs = cols["image"]
            labels = cols[lbl]

            for img, lab in zip(imgs, labels):
                # HF image column is either {"bytes":..,"path":..} or a path str.
                if isinstance(img, dict):
                    raw = img.get("bytes")
                elif isinstance(img, (bytes, bytearray)):
                    raw = bytes(img)
                else:
                    raw = None

                if raw is None:
                    p = img.get("path") if isinstance(img, dict) else img
                    if p and os.path.exists(p):
                        raw = Path(p).read_bytes()
                    else:
                        skipped += 1
                        continue

                idx = int(lab)
                if idx >= len(cfg["classes"]):
                    skipped += 1
                    row += 1
                    continue
                name = cfg["classes"][idx]

                dest = out_root / name / f"{row:06d}.jpg"
                save_image(raw, dest)
                counts[name] += 1
                row += 1

        shards = list_shards(repo)
        print(f"  shard {si+1}/{len(shards)} done -> {sum(counts.values())} images "
              f"({time.time()-t0:.0f}s)", flush=True)
        os.remove(path)  # reclaim the ~2GB of parquets as we go

    (out_root / "_counts.json").write_text(json.dumps(counts, indent=2))
    print(f"[{organ}] TOTAL {sum(counts.values())} in {time.time()-t0:.0f}s  skipped={skipped}", flush=True)
    print(f"[{organ}] {counts}", flush=True)
    return counts


def main() -> None:
    organs = sys.argv[1:] or list(DATASETS)
    RAW.mkdir(parents=True, exist_ok=True)
    summary = {}
    for organ in organs:
        summary[organ] = process(organ)
    print("\n=== SUMMARY ===")
    for o, c in summary.items():
        print(f"{o:8s} {sum(c.values()):7d}  {c}")


if __name__ == "__main__":
    main()