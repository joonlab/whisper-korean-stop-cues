#!/usr/bin/env python3
"""gh1209_review_inputs.py — 건휘 v5(12-09) 맥락 없는 검수 입력을 만든다. 표준 라이브러리 + pdftotext.

usage:
  /usr/bin/python3 scripts/v2/gh1208_review_inputs.py build <out_dir>
      out_dir/manuscript.txt : paper/main.pdf(v5 빌드, 브랜치 gh-v5-20261209) 전체 렌더 텍스트 + 심은 결함 2개
      out_dir/MANIFEST.tsv   : 파일별 bytes·sha256
  심은 결함 정의는 review/v2/phase12_v5/planted_secret.json 에서 읽는다
  (검수가 끝날 때까지 sha256 만 커밋, 본문은 검수 뒤 커밋).
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SECRET = os.path.join(ROOT, "review/v2/phase12_v5/planted_secret.json")


def build(out):
    os.makedirs(out, exist_ok=False)
    txt = subprocess.run(["pdftotext", os.path.join(ROOT, "paper/main.pdf"), "-"],
                         capture_output=True, text=True, check=True).stdout
    for d in json.load(open(SECRET, encoding="utf-8"))["defects"]:
        for e in d.get("edits", [d]):
            assert txt.count(e["find"]) == 1, d["id"]
            txt = txt.replace(e["find"], e["replace"])
    open(os.path.join(out, "manuscript.txt"), "w", encoding="utf-8").write(txt)
    with open(os.path.join(out, "MANIFEST.tsv"), "w", encoding="utf-8") as fh:
        fh.write("file\tbytes\tsha256\n")
        b = txt.encode("utf-8")
        fh.write(f"manuscript.txt\t{len(b)}\t{hashlib.sha256(b).hexdigest()}\n")
    print(open(os.path.join(out, "MANIFEST.tsv")).read())


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        sys.exit(__doc__)
    build(os.path.abspath(sys.argv[2]))
