"""
End-to-end sanity check on held-out test images.

Runs the real router + specialist stack (not just the Keras metrics) over a
random sample per organ and reports:
  - routing accuracy (router organ == folder organ)
  - specialist accuracy when the organ is forced (so routing errors are isolated)

    python scripts/verify_predictions.py --per-organ 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app import config  # noqa: E402
from app.inference import ENGINE  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-organ", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []

    for organ in config.ORGANS:
        manifest = config.SPLIT_DIR / f"{organ}.json"
        if not manifest.exists():
            print(f"[{organ}] no manifest, skipped")
            continue
        data = json.loads(manifest.read_text())
        seen = defaultdict(int)

        for class_name, buckets in data.items():
            for path in buckets.get("test", []):
                seen[class_name] += 1

        counts = {"routed_ok": 0, "forced_ok": 0, "n": 0, "per_class": defaultdict(lambda: [0, 0])}
        for class_name, buckets in data.items():
            test_paths = buckets.get("test", [])
            take = min(len(test_paths), max(2, args.per_organ // max(1, len(data))))
            for path in rng.sample(test_paths, take):
                payload = Path(path).read_bytes()
                auto = ENGINE.predict(payload, organ="auto")
                forced = ENGINE.predict(payload, organ=organ)
                counts["n"] += 1
                counts["routed_ok"] += int(auto["organ"] == organ)
                counts["forced_ok"] += int(forced["prediction"] == class_name)
                counts["per_class"][class_name][0] += int(forced["prediction"] == class_name)
                counts["per_class"][class_name][1] += 1

        rows.append((organ, counts))

    print(f"{'organ':8s} {'n':>4s} {'routing':>9s} {'specialist':>11s}   per-class")
    for organ, c in rows:
        per = "  ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(c["per_class"].items()))
        print(
            f"{organ:8s} {c['n']:4d} {c['routed_ok']/max(1,c['n']):9.1%} "
            f"{c['forced_ok']/max(1,c['n']):11.1%}   {per}"
        )


if __name__ == "__main__":
    main()
