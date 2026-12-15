#!/usr/bin/env python3
"""v10_arxiv_src.py — 레포 원고(paper/)에서 arXiv 소스 사본을 만든다. 레포 원고는 고치지 않는다.

usage: /usr/bin/python3 scripts/v2/v10_arxiv_src.py <out_dir>
       (out_dir 이 이미 있으면 멈춘다. 지우지 않는다.)

하는 일
  1. 컴파일 소스(main.tex·numbers_v2.tex·sec/0[2-8]_*.tex·sec/A_appendix.tex·tables_v2/*.tex)와
     refs.bib·acl.sty·acl_natbib.bst·main.bbl 를 복사한다.
  2. 원고가 \\includegraphics 로 쓰는 그림만 ../figures/v2/ 에서 out_dir/figures/ 로 복사하고
     경로 '../figures/v2/' 를 'figures/' 로 바꾼다(arXiv 는 제출 폴더 루트에서 컴파일한다).
  3. 줄 끝 내부 검사 주석을 걷는다:
       정규식  (?<!\\)%[ \t]*(num-ok|term-ok|codemap-ok|W-7)\b.*$   →   '%'
       - (?<!\\) : 바로 앞이 백슬래시인 '\%'(조판되는 퍼센트 기호)는 주석 시작이 아니므로 건드리지 않는다.
       - '%' 는 남긴다: 줄 끝 '%' 는 줄바꿈 공백을 먹는다. '%' 까지 지우면 공백이 생겨 조판이 바뀔 수 있다.
     그리고 한글이 들어간 주석만 있는 줄(내부 작업 메모)은 줄째 지운다(주석만 있는 줄은 출력에 영향이 없다).
  4. 바꾼 줄 수를 out_dir 밖 표준출력으로 알린다.
"""
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = os.path.join(ROOT, "paper")
LINT = re.compile(r"(?<!\\)%[ \t]*(num-ok|term-ok|codemap-ok|W-7)\b.*$")
KCOMMENT = re.compile(r"^[ \t]*%.*[가-힣]")
FIG = re.compile(r"\.\./figures/v2/([A-Za-z0-9_\-]+\.pdf)")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    out = os.path.abspath(sys.argv[1])
    if os.path.exists(out):
        sys.exit(f"이미 있음: {out}")
    tex = ["main.tex", "numbers_v2.tex"]
    tex += sorted("sec/" + f for f in os.listdir(os.path.join(P, "sec"))
                  if re.fullmatch(r"0[2-8]_[A-Za-z0-9_]+\.tex|A_appendix\.tex", f))
    tex += sorted("tables_v2/" + f for f in os.listdir(os.path.join(P, "tables_v2")) if f.endswith(".tex"))
    other = ["refs.bib", "acl.sty", "acl_natbib.bst", "main.bbl"]
    n_lint = n_kline = n_fig = 0
    figs = set()
    for rel in tex:
        src = open(os.path.join(P, rel), encoding="utf-8").read().split("\n")
        dst = []
        for line in src:
            if KCOMMENT.match(line):
                n_kline += 1
                continue
            new = LINT.sub("%", line)
            n_lint += new != line
            for m in FIG.finditer(new):
                figs.add(m.group(1))
            new2 = FIG.sub(r"figures/\1", new)
            n_fig += new2 != new
            dst.append(new2)
        os.makedirs(os.path.dirname(os.path.join(out, rel)) or out, exist_ok=True)
        open(os.path.join(out, rel), "w", encoding="utf-8").write("\n".join(dst))
    for rel in other:
        shutil.copy2(os.path.join(P, rel), os.path.join(out, rel))
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for f in sorted(figs):
        shutil.copy2(os.path.join(ROOT, "figures", "v2", f), os.path.join(out, "figures", f))
    print(f"tex {len(tex)} · 기타 {len(other)} · 그림 {len(figs)}")
    print(f"걷은 lint 주석 줄 {n_lint} · 지운 한글 주석 줄 {n_kline} · 그림 경로 바꾼 줄 {n_fig}")


if __name__ == "__main__":
    main()
