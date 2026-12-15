#!/bin/bash
# reproduce.sh — rebuild every number, table, and figure of the paper from the stored outputs in results/.
# No recognition, LLM call, or fine-tuning is run. Requires Python 3.12 with requirements.lock.txt and poppler (pdftoppm).
# Run from anywhere: bash reproduce.sh [python]
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${1:-python3}"
for s in final_derived v8_tables v7_fig_F1 v7_fig_F2 v7_fig_F3 v7_fig_F4 v7_fig_F5 v7_fig_F6 v7_fig_F7 v7_fig_F8 v7_fig_F9 v7_fig_F10 v7_fig_F11 v7_fig_F12; do
  echo "== $s"; "$PY" "$HERE/scripts/v2/$s.py" > /dev/null
done
# Number macros: in a clone with the original history use `scripts/v2/v8_numbers.py --check`;
# in this curated repository the plan-commit aliases are checked against HASHES.md instead.
echo "== numbers"; "$PY" "$HERE/scripts/v2/final_check_numbers_nohistory.py"
echo "== diff against committed outputs (should list only figure metadata and generated JSON metadata)"
git -C "$HERE" status --short -- paper results figures || true
