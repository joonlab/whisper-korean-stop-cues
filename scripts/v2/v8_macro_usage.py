#!/usr/bin/env python3
"""v8_macro_usage.py — 원고에서 수치 매크로가 쓰인 문장마다 claims_v2.csv 의 definition·status 를 나란히 적는다.

출력: reports/v8_macro_usage.md (|파일|매크로|값|status|definition|문장|). 정의 대조(reports/v8_number_audit.md)의 입력이다.
usage: python3 scripts/v2/v8_macro_usage.py
"""
import csv, glob, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
claims = {r["macro"]: r for r in csv.DictReader(open(os.path.join(ROOT, "paper/claims_v2.csv"), encoding="utf-8"))}
files = [os.path.join(ROOT, "paper/main.tex")] + sorted(glob.glob(os.path.join(ROOT, "paper/sec/*.tex"))) + sorted(glob.glob(os.path.join(ROOT, "paper/tables_v2/*.tex")))
rows, unused = [], set(claims)
for f in files:
    txt = "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in open(f, encoding="utf-8").read().splitlines())
    for sent in re.split(r"(?<=[.;])\s+(?=[A-Z\\])|\n\n", txt):
        for m in re.findall(r"\\([A-Za-z]+)", sent):
            if m in claims:
                unused.discard(m)
                c = claims[m]
                s = re.sub(r"\s+", " ", sent).strip().replace("|", "/")
                rows.append(f"| {os.path.relpath(f, ROOT)} | \\{m} | {c['value']} | {c['status']} | {c['definition'].replace('|', '/')} | {s[:300]} |")
out = ["# 매크로 사용 목록 (자동 생성: scripts/v2/v8_macro_usage.py)", "",
       f"- 매크로 {len(claims)}개 중 원고에서 쓰인 것 {len(claims) - len(unused)}개, 아직 안 쓰인 것 {len(unused)}개.", "",
       "| 파일 | 매크로 | 값 | status | definition | 문장 |", "|---|---|---|---|---|---|"] + rows
out += ["", "## 아직 안 쓰인 매크로", "", ", ".join(sorted(unused))]
open(os.path.join(ROOT, "reports/v8_macro_usage.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"rows {len(rows)}, used {len(claims) - len(unused)}, unused {len(unused)}")
