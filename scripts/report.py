"""Aggregate model metrics into a markdown table.

    python scripts/report.py            # markdown to stdout
    python scripts/report.py --write    # also writes docs/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app import config  # noqa: E402

ORDER = ["router", "brain_tumor", "bone_fracture", "pneumonia", "kidney_disease"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    lines = [
        "| Model | Classes | Test acc | Macro F1 | Best val acc | Epochs | Params |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in ORDER:
        path = config.metrics_path(name)
        if not path.exists():
            lines.append(f"| `{name}` | — | not trained | — | — | — | — |")
            continue
        m = json.loads(path.read_text())
        params = m.get("params")
        lines.append(
            "| `{name}` | {classes} | {acc} | {f1} | {val} | {epochs} | {params} |".format(
                name=name,
                classes=len(m.get("classes", [])),
                acc=f"{m['test_accuracy']:.3f}" if "test_accuracy" in m else "—",
                f1=f"{m['test_macro_f1']:.3f}" if "test_macro_f1" in m else "—",
                val=f"{m['best_val_accuracy']:.3f}" if "best_val_accuracy" in m else "—",
                epochs=m.get("epochs_run", "—"),
                params=f"{params/1e6:.2f} M" if params else "—",
            )
        )

    table = "\n".join(lines)
    print(table)
    if args.write:
        out = ROOT / "docs" / "RESULTS.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("# Measured results\n\n" + table + "\n", encoding="utf-8")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
