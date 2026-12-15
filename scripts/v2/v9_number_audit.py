#!/usr/bin/env python3
"""v9_number_audit.py — turn 154: V9 에서 새로 넣거나 바꾼 매크로를 생성기(v8_numbers.py)와 다른 코드로 원천 JSON 과 대조한다.

대상: scripts/v2/v8_numbers_spec.tsv.bak-20261130T1700-t154 에 없던 행 + 자릿수를 바꾼 FtWfDiffOneH.
검사: (1) JSON 값을 float 반올림(round-half-even 아님, 문자열 포맷)으로 다시 만들어 numbers_v2.tex 값과 수치 비교
      (2) claims_v2.csv 의 value·source·key 가 spec 과 같은지 (3) 원고(tex)에서 쓰였는지.
출력: reports/v9_number_audit.md
usage: python3 scripts/v2/v9_number_audit.py
"""
import csv, glob, json, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = lambda r: os.path.join(ROOT, r)
old = {l.split("\t")[0] for l in open(P("scripts/v2/v8_numbers_spec.tsv.bak-20261130T1700-t154"), encoding="utf-8")}
spec = [dict(zip(["macro", "source", "key", "scale", "decimals", "sign", "unit", "status", "definition"], l.rstrip("\n").split("\t")))
        for l in open(P("scripts/v2/v8_numbers_spec.tsv"), encoding="utf-8")][1:]
target = [s for s in spec if s["macro"] not in old or s["macro"] == "FtWfDiffOneH"]
defs = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", open(P("paper/numbers_v2.tex"), encoding="utf-8").read()))
claims = {r["macro"].lstrip("\\"): r for r in csv.DictReader(open(P("paper/claims_v2.csv"), encoding="utf-8"))}
tex = ""
for f in [P("paper/main.tex")] + glob.glob(P("paper/sec/*.tex")) + glob.glob(P("paper/tables_v2/*.tex")):
    tex += "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in open(f, encoding="utf-8").read().splitlines())


def get(src, key):
    cur = json.load(open(P(src), encoding="utf-8"))
    for part in [x for x in key.split(".") if x]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


out, bad = [], 0
for s in target:
    m = s["macro"]
    v = get(s["source"], s["key"])
    shown = defs.get(m)
    if isinstance(v, str):
        ok = shown == v
        exp = v
    else:
        x = float(v) * (100 if s["scale"] == "100" else 1)
        d = int(s["decimals"])
        exp = f"{x:.{d}f}"
        got = shown.replace("$-$", "-").replace("+", "").replace(",", "") if shown else None
        ok = got is not None and abs(float(got) - x) <= 0.5 * 10 ** (-d) + 1e-9
    c = claims.get(m, {})
    ok_c = c.get("value") == shown and c.get("source") == s["source"] and c.get("key") == s["key"]
    used = re.search(r"\\" + m + r"(?![A-Za-z])", tex) is not None
    bad += (not ok) + (not ok_c)
    out.append(f"| {m} | {shown} | {exp} | {'OK' if ok else 'FAIL'} | {'OK' if ok_c else 'FAIL'} | {'yes' if used else 'no'} | {s['status']} |")
used_n = sum(1 for r in out if "| yes |" in r)
hdr = ["# V9 새 매크로 대조 (turn 154, scripts/v2/v9_number_audit.py)", "",
       f"- 대상 {len(target)}개(새 행 + FtWfDiffOneH 자릿수 변경). 값 불일치·claims 불일치 합 **{bad}**. 원고에서 쓰인 것 {used_n}개.",
       "- 기대값은 생성기와 다른 코드(파이썬 문자열 포맷)로 JSON×scale 을 다시 만든 것이다. 비교는 표시 자릿수 반올림 허용 오차 안.", "",
       "| 매크로 | 원고 값 | JSON 재계산 | 값 | claims | 원고 사용 | status |", "|---|---|---|---|---|---|---|"]
open(P("reports/v9_number_audit.md"), "w", encoding="utf-8").write("\n".join(hdr + out) + "\n")
print(f"targets {len(target)} mismatches {bad} used {used_n}")
