"""V9 2라운드 맥락 없는 검수자 입력 묶음 (turn 155).

1라운드(scripts/v2/v9_review_inputs.py)와 같은 가림·사본 규칙을 쓰고, 다른 점은 셋이다.
  - 심은 결함을 넣지 않는다(수렴 측정이 목적, v9_plan E).
  - ①② 에 1라운드 변경표 영어판(review/v2/phase9_round2_changes_en.md)을 `changes_round1.md` 로 준다.
  - ③ 표본은 V9 에서 새로 넣은 매크로(spec .bak-20261130T1700-t154 에 없던 행, 숫자만)에서 층화 무작위 N개, 새 시드.
모드:
  build                      review/v2/phase9r2_inputs/<역할>/ 와 정답지(review/v2/phase9r2_recalc_answer_key.csv)를 만든다.
  materialize <역할> <dest>  입력을 dest 로 그대로 복사한다(바꾸는 것 없음).
실행: /usr/bin/python3 -I <루트>/scripts/v2/v9r2_review_inputs.py build [N]
"""
import csv
import importlib.util
import io
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v9r1", ROOT / "scripts/v2/v9_review_inputs.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)

OUT = ROOT / "review/v2/phase9r2_inputs"
SEED = 2026113055
CHANGES = ROOT / "review/v2/phase9_round2_changes_en.md"


def new_macros():
    old = {l.split("\t")[0] for l in (ROOT / "scripts/v2/v8_numbers_spec.tsv.bak-20261130T1700-t154").open(encoding="utf-8")}
    rows = [l.rstrip("\n").split("\t") for l in (ROOT / "scripts/v2/v8_numbers_spec.tsv").open(encoding="utf-8")][1:]
    return {r[0] for r in rows if r[0] not in old}


def build(n):
    if OUT.exists():
        raise SystemExit(f"{OUT} 가 이미 있다")
    rng = random.Random(SEED)
    text = r1.pdf_text()
    man = {"pdf": "paper/main.pdf", "pdf_sha256": r1.sha256(r1.PDF), "seed": SEED, "planted_defects": "none (round 2)",
           "generator": "scripts/v2/v9r2_review_inputs.py build", "roles": {}}
    rows = list(csv.DictReader((ROOT / "paper/claims_v2.csv").open(encoding="utf-8")))

    # ① TACL
    d = OUT / "tacl"
    d.mkdir(parents=True)
    (d / "paper_text.txt").write_text(text, encoding="utf-8")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    nred = 0
    for r in rows:
        r2 = dict(r)
        r2["definition"], k = r1.redact(r["definition"])
        nred += k
        w.writerow(r2)
    (d / "claims_v2.csv").write_text(buf.getvalue(), encoding="utf-8")
    shutil.copy2(CHANGES, d / "changes_round1.md")
    man["roles"]["tacl"] = {"files": ["paper_text.txt", "claims_v2.csv", "changes_round1.md"], "definition_redactions": nred}

    # ② 음성학
    d = OUT / "phon"
    d.mkdir(parents=True)
    (d / "paper_text.txt").write_text(text, encoding="utf-8")
    refs = list(csv.DictReader((ROOT / "paper/refs_verified.csv").open(encoding="utf-8")))
    cited = set()
    for tex in [ROOT / "paper/main.tex", *sorted((ROOT / "paper/sec").glob("*.tex"))]:
        for m in re.finditer(r"\\cite[pt]?\*?\{([^}]*)\}", tex.read_text(encoding="utf-8")):
            cited.update(k.strip() for k in m.group(1).split(","))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=r1.REF_COLS, lineterminator="\n")
    w.writeheader()
    nref = 0
    for r in refs:
        if r["key"] not in cited:
            continue
        r2 = {c: r[c] for c in r1.REF_COLS}
        for c in r1.REF_COLS:
            r2[c], _ = r1.redact(r2[c])
        w.writerow(r2)
        nref += 1
    (d / "refs_cited.csv").write_text(buf.getvalue(), encoding="utf-8")
    for name, src in r1.FIGS.items():
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(ROOT / src), str(d / name[:-4])], check=True)
    shutil.copy2(CHANGES, d / "changes_round1.md")
    man["roles"]["phon"] = {"files": ["paper_text.txt", "refs_cited.csv", *r1.FIGS, "changes_round1.md"], "refs_rows": nref,
                            "hwang2026causal": "ledger row as corrected in round 1 (fulltext, verbatim evidence)"}

    # ③ 재계산
    d = OUT / "recalc"
    (d / "data").mkdir(parents=True)
    (d / "paper_text.txt").write_text(text, encoding="utf-8")
    ctx, prev = {}, ""
    for r in rows:
        dfn = r["definition"]
        if re.match(r"(lower|upper|same)\b", dfn, re.I) and prev:
            ctx[r["macro"]] = f"{dfn} [of: {prev}]"
        else:
            prev = dfn
            ctx[r["macro"]] = dfn
    newm = new_macros()
    pool = [r for r in rows if r["macro"] in newm and re.fullmatch(r"(\$-\$|[+-])?[\d,]*\.?\d+", r["value"])]
    sample, quota = r1.stratified_sample(pool, n, rng)
    srcs = sorted({r["source"] for r in rows if r["source"] != "results/v2/stats/v8_paper_alias.json"})
    jstat = Counter()
    for s in srcs:
        o = json.loads((ROOT / s).read_text(encoding="utf-8"))
        o2 = r1.walk_redact(o, jstat)
        assert list(r1.numeric_leaves(o)) == list(r1.numeric_leaves(o2)), s
        dst = d / "data" / s
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(o2, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "status", "unit", "definition"])
    kb = io.StringIO()
    kw = csv.writer(kb, lineterminator="\n")
    kw.writerow(["id", "macro", "value", "scale", "source", "key"])
    for i, r in enumerate(sample):
        dfn, _ = r1.redact(ctx[r["macro"]])
        w.writerow([f"r{i + 1:02d}", r["status"], r["unit"], dfn])
        kw.writerow([f"r{i + 1:02d}", r["macro"], r["value"], r["scale"], r["source"], r["key"]])
    (d / "targets.csv").write_text(buf.getvalue(), encoding="utf-8")
    (ROOT / "review/v2/phase9r2_recalc_answer_key.csv").write_text(kb.getvalue(), encoding="utf-8")
    man["roles"]["recalc"] = {"files": ["paper_text.txt", "targets.csv", f"data/ ({len(srcs)} JSON)"],
                              "population": f"{len(pool)} numeric macros added in V9 (of {len(newm)} new rows)",
                              "sample": n, "quota_by_status": quota, "json_redaction": dict(jstat),
                              "answer_key": "review/v2/phase9r2_recalc_answer_key.csv (not given to the reviewer)"}
    OUT.mkdir(exist_ok=True)
    old_out = r1.OUT
    r1.OUT = OUT
    man["leak_scan"] = r1.leak_scan(OUT)
    r1.OUT = old_out
    man["sha256"] = {str(f.relative_to(OUT)): r1.sha256(f) for f in sorted(OUT.rglob("*")) if f.is_file()}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, ensure_ascii=False, indent=1))


def materialize(role, dest):
    src = OUT / role
    assert src.is_dir(), src
    dest.mkdir(parents=True, exist_ok=False)
    for f in src.rglob("*"):
        if f.is_file():
            t = dest / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    print(f"materialized {role} -> {dest} (no changes)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 15)
    elif sys.argv[1:2] == ["materialize"] and len(sys.argv) == 4:
        materialize(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
