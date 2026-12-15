#!/bin/bash
# v8_build.sh — V8 원고 빌드: 수치 생성·대조 → 검사 → tectonic 컴파일 → 로그 검사 → PNG 렌더 → 판정기.
# usage: bash scripts/v2/v8_build.sh <PNG 출력 폴더(절대경로)> [--strict]
#   --strict 이면 v8_lint 걸림이 있을 때 컴파일 전에 멈춘다(기본은 경고만).
# 모든 경로는 절대경로다(cd 를 쓰지 않는다).
set -u
R="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?PNG 출력 폴더 절대경로}"
STRICT="${2:-}"
PY="$R/.venv/bin/python"
# 표 스크립트가 표 칸 spec 을 쓰므로 표를 먼저, 수치를 다음에 만든다.
if [ -f "$R/scripts/v2/v8_tables.py" ]; then echo "== 1a. tables"; "$PY" "$R/scripts/v2/v8_tables.py" || exit 1; fi
echo "== 1b. numbers"; "$PY" "$R/scripts/v2/v8_numbers.py" || exit 1
echo "== 2. lint"; /usr/bin/python3 "$R/scripts/v2/v8_lint.py" all; LRC=$?
if [ "$LRC" != 0 ] && [ "$STRICT" = "--strict" ]; then echo "lint 걸림 — 멈춤"; exit 1; fi
echo "== 3. compile"; /opt/homebrew/bin/tectonic -X compile "$R/paper/main.tex" --keep-logs --keep-intermediates || exit 1
echo "== 4. log"; grep -n "Overfull\|Underfull.*badness 10000\|undefined\|Missing character\|Font shape .* undefined" "$R/paper/main.log" && echo "(위 경고를 고칠 것)" || echo "log 경고 0"
echo "== 5. render → $OUT"; mkdir -p "$OUT"; /opt/homebrew/bin/pdftoppm -r 110 -png "$R/paper/main.pdf" "$OUT/p"; ls "$OUT" | wc -l
echo "== 6. check_v2 V8"; RELAY_ROOT="$R" /usr/bin/python3 "$R/tools/verify/check_v2.py" V8
