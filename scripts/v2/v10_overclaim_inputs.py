#!/usr/bin/env python3
"""v10_overclaim_inputs.py — turn 162 과장 점검 검수 입력을 만든다. 표준 라이브러리 + pdftotext.

usage:
  /usr/bin/python3 scripts/v2/v10_overclaim_inputs.py build <out_dir>
      out_dir/REPORT_KO_v2.md      : 레포 보고 사본(경로를 <ROOT> 로) + 심은 결함 2개 적용
      out_dir/README_건휘_v2.md     : 사본(경로를 <ROOT> 로)
      out_dir/manuscript_excerpt.txt: 렌더 PDF 텍스트에서 초록(1쪽 왼쪽 단) · §6.3 «Free transcription» 단락 · §8·한계·윤리 절
      out_dir/MANIFEST.tsv         : 파일별 bytes·sha256
  심은 결함 정의는 review/v2/phase10_overclaim/planted_secret.json 에서 읽는다
  (검수가 끝날 때까지 sha256 만 커밋, 본문은 검수 뒤 커밋).
레포 보고·README 는 고치지 않는다.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SECRET = os.path.join(ROOT, "review/v2/phase10_overclaim/planted_secret.json")
SLICES = [("ABSTRACT", "Abstract", "1 Introduction"),
          ("SECTION 6.3 (paragraph 'Free transcription')", "Free transcription.", "them from the cues."),
          ("SECTION 8 DISCUSSION, LIMITATIONS, ETHICAL CONSIDERATIONS", "8 Discussion", "Acknowledgments")]


def rewrite(s):
    return s.replace(ROOT, "<ROOT>").replace("~", "~").replace("/private/tmp", "<tmp>")


def build(out):
    os.makedirs(out, exist_ok=False)
    rep = rewrite(open(os.path.join(ROOT, "REPORT_KO_v2.md"), encoding="utf-8").read())
    for d in json.load(open(SECRET, encoding="utf-8"))["defects"]:
        assert rep.count(d["find"]) == 1, d["id"]
        rep = rep.replace(d["find"], d["replace"])
    open(os.path.join(out, "REPORT_KO_v2.md"), "w", encoding="utf-8").write(rep)
    readme = rewrite(open(os.path.join(ROOT, "50_인계/건휘_v2/README_건휘_v2.md"), encoding="utf-8").read())
    open(os.path.join(out, "README_건휘_v2.md"), "w", encoding="utf-8").write(readme)
    full = subprocess.run(["pdftotext", os.path.join(ROOT, "paper/main.pdf"), "-"],
                          capture_output=True, text=True, check=True).stdout
    # 초록: 1쪽 왼쪽 단만 잘라 읽는다(전체 읽기 순서는 오른쪽 단 서론을 섞는다)
    p1 = subprocess.run(["pdftotext", "-f", "1", "-l", "1", "-r", "72", "-x", "0", "-y", "0", "-W", "300", "-H", "842",
                         os.path.join(ROOT, "paper/main.pdf"), "-"], capture_output=True, text=True, check=True).stdout
    parts = [f"===== ABSTRACT =====\n{p1[p1.find('Abstract'):p1.find('1 Introduction')].strip()}\n"]
    for name, a, b in SLICES[1:]:
        i = full.find(a)
        j = full.find(b, i + 1)
        assert i >= 0 and j > i, name
        j += len(b) if b == "them from the cues." else 0
        parts.append(f"===== {name} =====\n{full[i:j].strip()}\n")
    open(os.path.join(out, "manuscript_excerpt.txt"), "w", encoding="utf-8").write("\n".join(parts))
    with open(os.path.join(out, "MANIFEST.tsv"), "w", encoding="utf-8") as fh:
        fh.write("file\tbytes\tsha256\n")
        for f in sorted(os.listdir(out)):
            if f == "MANIFEST.tsv":
                continue
            b = open(os.path.join(out, f), "rb").read()
            fh.write(f"{f}\t{len(b)}\t{hashlib.sha256(b).hexdigest()}\n")
    print(open(os.path.join(out, "MANIFEST.tsv")).read())


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        sys.exit(__doc__)
    build(os.path.abspath(sys.argv[2]))
