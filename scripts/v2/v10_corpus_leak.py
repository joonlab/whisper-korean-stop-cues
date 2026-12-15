#!/usr/bin/env python3
"""v10_corpus_leak.py — 건휘용 묶음에 코퍼스 정답(전사) 문장이 새는지 검사한다.

usage: <venv python> scripts/v2/v10_corpus_leak.py [--min-len N] [--json OUT] PATH [PATH ...]
       PATH 는 파일 또는 폴더(폴더면 아래 텍스트 파일 전부: .md .txt .tex .bib .bbl .csv .tsv .json .py .sty .bst)

정답 집합(코퍼스 원문 전부, 우리가 쓴 분할보다 넓게 잡는다)
  - Zeroth-Korean: data/raw/kresnik__zeroth_korean/data/{train-*,test-*}.parquet 의 text 열 전부
  - FLEURS ko_kr: data/raw/google__fleurs/data/ko_kr/{dev,test}.tsv 의 원문 전사(3열)·정규화 전사(4열)
    (FLEURS train 은 받지 않았고 실험에도 쓰지 않았다)
  - data/manifest.jsonl 의 ref(위 둘의 부분집합이지만 실험이 실제로 쓴 정규화 형태라 함께 넣는다)

정규화(띄어쓰기·문장부호 변형을 잡기 위해)
  한글 음절(가–힣)·숫자·로마자만 남기고 나머지(공백·문장부호·기호)를 모두 지운다. 로마자는 소문자로.
  → «달 이 뜬다.» 와 «달이뜬다» 는 같은 문자열이 된다.

대조
  정답마다 정규화 문자열의 길이 N(기본 10) 조각을 모두 집합에 넣는다.
  대상 파일은 줄마다 정규화한 뒤 길이 N 조각을 집합과 대조한다.
  조각이 한글 음절을 N-2 개 미만 담으면(숫자·로마자 위주) 대조하지 않는다.
  일치하면 «파일:줄 · 일치 조각 · 그 조각을 가진 정답 수 · 정답 예시 id» 를 낸다.

출력: 표준출력에 요약(파일:줄·일치 조각 수·정답 id), --json 이면 전체 결과.
  정답 원문과 일치 조각 문자열은 어디에도 쓰지 않는다(조각은 sha1 앞 12자만). 결과 파일이 또 하나의 유출원이 되지 않게
  (turn 160 깨뜨리기에서 결과 JSON 이 조각을 담아 재검사에 걸린 것을 보고 바꿨다).
종료 코드: 일치 0 이면 0, 있으면 1.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
KEEP = re.compile(r"[^0-9a-z가-힣]")
HANGUL = re.compile(r"[가-힣]")
EXTS = {".md", ".txt", ".tex", ".bib", ".bbl", ".csv", ".tsv", ".json", ".py", ".sty", ".bst"}


def norm(s):
    return KEEP.sub("", s.lower())


def load_refs():
    refs = []  # (source_id, text)
    import pyarrow.parquet as pq
    zfiles = sorted(glob.glob(os.path.join(ROOT, "data/raw/kresnik__zeroth_korean/data/*.parquet")))
    for f in zfiles:
        t = pq.read_table(f, columns=["id", "text"]).to_pydict()
        refs += [(f"zeroth:{i}", x) for i, x in zip(t["id"], t["text"])]
    fl = 0
    for split in ("dev", "test"):
        p = os.path.join(ROOT, f"data/raw/google__fleurs/data/ko_kr/{split}.tsv")
        with open(p, encoding="utf-8") as fh:
            for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(row) >= 4:  # id, 파일명, 원문 전사, 정규화 전사, …
                    refs.append((f"fleurs:{split}:{row[0]}:raw", row[2]))
                    refs.append((f"fleurs:{split}:{row[0]}:norm", row[3]))
                    fl += 1
    mn = 0
    with open(os.path.join(ROOT, "data/manifest.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            refs.append((f"manifest:{d['id']}", d["ref"]))
            mn += 1
    info = {"zeroth_parquet_files": len(zfiles),
            "zeroth_utts": sum(1 for r in refs if r[0].startswith("zeroth:")),
            "fleurs_rows": fl, "manifest_refs": mn, "ref_strings": len(refs)}
    return refs, info


def build_index(refs, n):
    idx = {}
    for rid, text in refs:
        s = norm(text)
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            if len(HANGUL.findall(g)) < n - 2:
                continue
            e = idx.get(g)
            if e is None:
                idx[g] = [1, rid]
            else:
                e[0] += 1
    return idx


def iter_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for dp, _, fs in os.walk(p):
                for f in sorted(fs):
                    if os.path.splitext(f)[1].lower() in EXTS:
                        yield os.path.join(dp, f)
        else:
            yield p


def scan(paths, idx, n):
    hits, nfiles, nwin = [], 0, 0
    for f in iter_files(paths):
        nfiles += 1
        try:
            lines = open(f, encoding="utf-8", errors="replace").read().split("\n")
        except OSError:
            continue
        for ln, line in enumerate(lines, 1):
            s = norm(line)
            seen = set()
            for i in range(len(s) - n + 1):
                g = s[i:i + n]
                if len(HANGUL.findall(g)) < n - 2:
                    continue
                nwin += 1
                if g in idx and g not in seen:
                    seen.add(g)
                    hits.append({"file": f, "line": ln,
                                 "gram_sha1": hashlib.sha1(g.encode()).hexdigest()[:12],
                                 "n_refs": idx[g][0], "example_ref_id": idx[g][1]})
    return hits, nfiles, nwin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--json")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    refs, info = load_refs()
    idx = build_index(refs, a.min_len)
    hits, nfiles, nwin = scan(a.paths, idx, a.min_len)
    out = {"min_len": a.min_len, "ref_info": info, "index_grams": len(idx),
           "files": nfiles, "windows_checked": nwin, "hits": len(hits),
           "hit_files": len({h["file"] for h in hits}), "detail": hits}
    print(f"정답 문자열 {info['ref_strings']}(Zeroth {info['zeroth_utts']} · FLEURS 행 {info['fleurs_rows']}×2 · manifest {info['manifest_refs']}) "
          f"· 길이 {a.min_len} 조각 {len(idx)}")
    print(f"대상 파일 {nfiles} · 대조한 조각 {nwin} · 일치 {len(hits)}(파일 {out['hit_files']})")
    by_line = {}
    for h in hits:
        by_line.setdefault((h["file"], h["line"]), []).append(h)
    for (f, ln), hs in list(by_line.items())[:50]:
        ids = sorted({h["example_ref_id"] for h in hs})[:3]
        print(f"  {os.path.relpath(f, ROOT)}:{ln}  일치 조각 {len(hs)} · 예 정답 id {', '.join(ids)}")
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
