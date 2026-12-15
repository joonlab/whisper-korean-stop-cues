#!/usr/bin/env python3
"""v10_zip.py — staging 폴더를 zip 으로 묶고 ZIP_MANIFEST.txt 를 쓴다. 표준 라이브러리만.

usage: /usr/bin/python3 scripts/v2/v10_zip.py <YYYYMMDD>
  입력: 50_인계/건휘_v2/_staging_v2/건휘_개정v2_<날짜>/  (+ _staging_v2/PATH_REWRITE.tsv)
  출력: 50_인계/건휘_v2/건휘_개정v2_<날짜>.zip  (이미 있으면 멈춘다)
        50_인계/건휘_v2/ZIP_MANIFEST.txt        (이미 있으면 멈춘다)
  - zip 안 경로는 «건휘_개정v2_<날짜>/…», 파일 이름은 NFC, UTF-8 표시(zipfile 기본). .DS_Store 는 넣지 않는다.
  - MANIFEST: 원고 기준 커밋(git HEAD), zip bytes·sha256, 경로 바꾼 파일·줄 수, 항목마다 path·bytes·sha256.
"""
import hashlib
import os
import subprocess
import sys
import unicodedata
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
H = os.path.join(ROOT, "50_인계", "건휘_v2")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = f"건휘_개정v2_{sys.argv[1]}"
    src = os.path.join(H, "_staging_v2", name)
    zp = os.path.join(H, name + ".zip")
    mp = os.path.join(H, "ZIP_MANIFEST.txt")
    for p in (zp, mp):
        if os.path.exists(p):
            sys.exit(f"이미 있음: {p}")
    rows = []
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for dp, dns, fs in os.walk(src):
            dns.sort()
            for f in sorted(fs):
                if f == ".DS_Store":
                    continue
                full = os.path.join(dp, f)
                arc = unicodedata.normalize("NFC", os.path.join(name, os.path.relpath(full, src)))
                b = open(full, "rb").read()
                z.write(full, arc)
                rows.append((arc, len(b), sha(b)))
    zb = open(zp, "rb").read()
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    pr = open(os.path.join(H, "_staging_v2", "PATH_REWRITE.tsv"), encoding="utf-8").read().strip().split("\n")[1:]
    with open(mp, "w", encoding="utf-8") as fh:
        fh.write(f"# ZIP_MANIFEST — {name}.zip\n")
        fh.write(f"# zip bytes {len(zb)} · sha256 {sha(zb)}\n")
        fh.write(f"# entries {len(rows)} files\n")
        fh.write(f"# 원고 기준 커밋(staging 을 만든 시점 HEAD) {head}\n")
        fh.write(f"# 경로 바꾼 파일 {len(pr)} · 줄 {sum(int(x.split(chr(9))[1]) for x in pr)} "
                 f"(<연구 루트> → <ROOT>, ~ → ~, /private/tmp → <tmp>; 목록은 _staging_v2/PATH_REWRITE.tsv)\n")
        fh.write("# path\tbytes\tsha256\n")
        for r in rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
    print(f"{zp}\nbytes {len(zb)} · sha256 {sha(zb)} · entries {len(rows)} · HEAD {head[:7]}")


if __name__ == "__main__":
    main()
