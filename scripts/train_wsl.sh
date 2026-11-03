#!/usr/bin/env bash
# Entry point used by the Windows Scheduled Task (survives editor restarts).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
exec bash "$ROOT/scripts/train_all.sh" "${*:-}" >> "$ROOT/logs/train_all.out" 2>&1
