#!/usr/bin/env python3
"""v10_staging.py — 건휘용 묶음 폴더를 만든다(zip 은 만들지 않는다). 표준 라이브러리만.

usage: /usr/bin/python3 scripts/v2/v10_staging.py <YYYYMMDD>
  → 50_인계/건휘_v2/_staging_v2/건휘_개정v2_<YYYYMMDD>/   (이미 있으면 멈춘다)
  → 50_인계/건휘_v2/_staging_v2/PATH_REWRITE.tsv         (경로를 바꾼 파일·줄 수)

넣는 것 (reports/v10_plan.md §3, D-V10-1·3)
  README_건휘_v2.md(50_인계/건휘_v2/ 의 원본) · REPORT_KO_v2.md · CHANGELOG_revision.md
  paper/  : 컴파일 소스 14 + refs.bib·acl.sty·acl_natbib.bst·main.bbl·main.pdf (레포와 같은 바이트)
  figures/v2/ : 원고가 \\includegraphics 로 쓰는 PDF 만
  arxiv_src/  : 50_인계/건휘_v2/arxiv_src 그대로
  reports/ : .bak-* 를 뺀 파일 전부(하위 폴더 포함), 경로만 바꿈
  prereg/  : 전부(.bak-* 제외)
경로 바꾸기(텍스트 파일, paper/·figures/·arxiv_src 는 제외 — 원고 소스에는 경로가 없다)
  <연구 루트 절대경로>  → <ROOT>
  ~          → ~
  /private/tmp         → <tmp>
  값·문장은 바꾸지 않는다. 레포 원본은 그대로다.
"""
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
H = os.path.join(ROOT, "50_인계", "건휘_v2")
BAK = re.compile(r"\.bak-")
TEXT = {".md", ".txt", ".json", ".tsv", ".csv", ".tex", ".py"}
REWRITES = [(ROOT, "<ROOT>"), ("~", "~"), ("/private/tmp", "<tmp>")]


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"\d{8}", sys.argv[1]):
        sys.exit(__doc__)
    base = os.path.join(H, "_staging_v2")
    out = os.path.join(base, f"건휘_개정v2_{sys.argv[1]}")
    if os.path.exists(out):
        sys.exit(f"이미 있음: {out}")
    P = os.path.join(ROOT, "paper")
    tex = ["main.tex", "numbers_v2.tex"]
    tex += ["sec/" + f for f in sorted(os.listdir(os.path.join(P, "sec")))
            if re.fullmatch(r"0[2-8]_[A-Za-z0-9_]+\.tex|A_appendix\.tex", f)]
    tex += ["tables_v2/" + f for f in sorted(os.listdir(os.path.join(P, "tables_v2"))) if f.endswith(".tex")]
    for rel in tex + ["refs.bib", "acl.sty", "acl_natbib.bst", "main.bbl", "main.pdf"]:
        copy(os.path.join(P, rel), os.path.join(out, "paper", rel))
    figs = set()
    for rel in tex:
        figs |= set(re.findall(r"\.\./figures/v2/([A-Za-z0-9_\-]+\.pdf)", open(os.path.join(P, rel), encoding="utf-8").read()))
    for f in sorted(figs):
        copy(os.path.join(ROOT, "figures", "v2", f), os.path.join(out, "figures", "v2", f))
    shutil.copytree(os.path.join(H, "arxiv_src"), os.path.join(out, "arxiv_src"))
    for d in ("reports", "prereg"):
        for dp, dns, fs in os.walk(os.path.join(ROOT, d)):
            dns[:] = [x for x in dns if not BAK.search(x)]
            for f in fs:
                if BAK.search(f) or f == ".DS_Store":
                    continue
                src = os.path.join(dp, f)
                copy(src, os.path.join(out, os.path.relpath(src, ROOT)))
    copy(os.path.join(ROOT, "CHANGELOG_revision.md"), os.path.join(out, "CHANGELOG_revision.md"))
    copy(os.path.join(ROOT, "REPORT_KO_v2.md"), os.path.join(out, "REPORT_KO_v2.md"))
    copy(os.path.join(H, "README_건휘_v2.md"), os.path.join(out, "README_건휘_v2.md"))
    # 경로 바꾸기
    log = []
    for dp, _, fs in os.walk(out):
        rel_dp = os.path.relpath(dp, out)
        if rel_dp.split(os.sep)[0] in ("paper", "figures", "arxiv_src"):
            continue
        for f in fs:
            if os.path.splitext(f)[1].lower() not in TEXT:
                continue
            p = os.path.join(dp, f)
            s = open(p, encoding="utf-8").read()
            lines = s.split("\n")
            n = 0
            new = []
            for line in lines:
                l2 = line
                for a, b in REWRITES:
                    l2 = l2.replace(a, b)
                n += l2 != line
                new.append(l2)
            if n:
                open(p, "w", encoding="utf-8").write("\n".join(new))
                log.append((os.path.relpath(p, out), n))
    with open(os.path.join(base, "PATH_REWRITE.tsv"), "w", encoding="utf-8") as fh:
        fh.write("file\tlines_changed\n")
        for r, n in sorted(log):
            fh.write(f"{r}\t{n}\n")
    nfile = sum(len(fs) for _, _, fs in os.walk(out))
    print(f"staging {out}\n파일 {nfile} · 그림 {len(figs)} · 경로 바꾼 파일 {len(log)} · 줄 {sum(n for _, n in log)}")


if __name__ == "__main__":
    main()
