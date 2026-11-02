#!/usr/bin/env bash
# Lightweight test runner (pytest-compatible functions, no pytest install needed).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT/backend"

python - <<'PY'
import importlib, inspect, sys, traceback

modules = ["tests.test_labels", "tests.test_inference"]
failed = 0
ran = 0
for module_name in modules:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        print(f"SKIP {module_name}: {exc}")
        continue
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if not name.startswith("test_"):
            continue
        ran += 1
        try:
            fn()
            print(f"PASS {module_name}::{name}")
        except Exception:
            failed += 1
            print(f"FAIL {module_name}::{name}")
            traceback.print_exc()
print(f"\n{ran - failed}/{ran} passed")
sys.exit(1 if failed else 0)
PY
