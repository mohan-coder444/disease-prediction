"""
Split the extracted class folders into train / val / test.

Paper Section 3.5: "Each category of image was placed into its own class based
folder and kept in two different folders depending on whether the split was
training or validation to facilitate supervised learning."

We add a held-out test split on top so the metrics in Phase 4 are measured on
images the network never saw. Splits are written as a single manifest so the
router training set can be drawn from the train split only -- otherwise router
and specialist would both be fitted on the same test images and the evaluation
would be meaningless.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from app.config import DATA_DIR, ORGANS

RAW = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"

RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
SEED = 1337


def split_organ(organ: str) -> dict:
    rng = random.Random(SEED)
    manifest: dict[str, list[str]] = {}
    counts: dict[str, dict[str, int]] = {}

    root = RAW / organ
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(cls_dir.glob("*.jpg"))
        rng.shuffle(files)
        n = len(files)
        n_tr = int(n * RATIOS["train"])
        n_va = int(n * RATIOS["val"])

        manifest[cls_dir.name] = {
            "train": [str(f) for f in files[:n_tr]],
            "val": [str(f) for f in files[n_tr:n_tr + n_va]],
            "test": [str(f) for f in files[n_tr + n_va:]],
        }
        counts[cls_dir.name] = {
            "train": n_tr,
            "val": n_va,
            "test": n - n_tr - n_va,
        }

    return {"manifest": manifest, "counts": counts}


def main() -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    for organ in ORGANS:
        if not (RAW / organ).exists():
            print(f"[{organ}] missing on disk, skipping")
            continue
        res = split_organ(organ)
        (SPLIT_DIR / f"{organ}.json").write_text(json.dumps(res["manifest"], indent=1))

        print(f"\n=== {organ} ===")
        for cls, c in res["counts"].items():
            print(f"  {cls:16s} train={c['train']:5d} val={c['val']:4d} test={c['test']:4d}")

    # ---- router training set: balanced sample across all four organs ------
    # Built from each organ's TRAIN split only. The paper treats organ routing
    # as an easy task, and balancing keeps a 4000-image chest set from
    # dominating a 1600-image brain set.
    per_organ = int(os.environ.get("DP_ROUTER_PER_ORGAN", "2500"))
    router: dict[str, list[str]] = {}
    for organ in ORGANS:
        f = SPLIT_DIR / f"{organ}.json"
        if not f.exists():
            continue
        man = json.loads(f.read_text())
        pool: list[str] = []
        for files in man.values():
            pool.extend(files["train"])
        rng.shuffle(pool)
        router[organ] = pool[:per_organ]
        print(f"[router] {organ}: {len(router[organ])} / {len(pool)} train images")

    (SPLIT_DIR / "router.json").write_text(json.dumps(router, indent=1))
    print(f"\nrouter total: {sum(len(v) for v in router.values())}")


if __name__ == "__main__":
    main()