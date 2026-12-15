"""V9 맥락 없는 검수자 입력 묶음 생성기 (turn 151).

두 가지 모드:
  build                      review/v2/phase9_inputs/<역할>/ 를 만든다(깨끗한 사본, 커밋 대상).
                             심은 결함 비밀 파일과 sha256 파일도 만든다(sha 만 먼저 커밋).
  materialize <역할> <dest>  검토 직전에 입력을 dest(맥락 없는 cwd)로 복사하고 심은 결함을 적용한다.
                             old 문자열이 사본에 정확히 한 번 있는지 assert 한다.

역할: tacl(① TACL/ARR 리뷰어) · phon(② 음성학 리뷰어) · recalc(③ 재계산 검수자)
원칙: 값(숫자)은 바꾸지 않는다. JSON 사본은 문자열의 내부 표지만 가리고, 숫자 잎이 원본과 같은지 assert 한다.
실행: /usr/bin/python3 -I <루트>/scripts/v2/v9_review_inputs.py build
"""
import csv
import hashlib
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
OUT = ROOT / "review/v2/phase9_inputs"
SECRET_DIR = ROOT / "review/v2"
PDF = ROOT / "paper/main.pdf"
SEED = 20261130
N_RECALC = 30

# 맥락 유출 검사용 표지(입력 묶음 전체에 grep). 원고가 정당하게 쓰는 낱말은 넣지 않는다.
LEAK_PAT = re.compile(
    r"D-V\d|D-E\d|num-ok|cite-ok|감독|작업판|준랩|박준|건휘|브리프|\bbrief\b|relay|HANDOFF|"
    r"PLAYBOOK|check_v2|판정기|심은|planted|B_cm|TH-tail|/Users/|airsmed|turn ?\d{3}",
    re.I,
)
# JSON·정의 문자열에서 가릴 것(값이 아닌 메타 문자열만)
REDACT = [
    (re.compile(re.escape(str(ROOT)) + r"/?"), "<ROOT>/"),
    (re.compile(r"D-[A-Z]+\d+(?:-\d+)?(?:[~·]\d+)*"), "[ref]"),
    (re.compile(r"turn ?\d{3}"), "[ref]"),
    (re.compile(r"감독"), "[reviewer]"),
    (re.compile(r"박준"), "[author]"),
]

FIGS = {  # (원고 그림 번호, 원 PDF) — 내부 F 번호를 파일명에 쓰지 않는다
    "fig3_cue_weights.png": "figures/v2/v7_F2_cue_weights.pdf",
    "fig4_category_boundaries.png": "figures/v2/v7_F3_category_boundary.pdf",
    "fig8_measurement_validity.png": "figures/v2/v7_F6_measurement_validity.pdf",
}
REF_COLS = ["key", "title", "authors", "year", "venue", "read_level", "claim_used", "evidence"]
HWANG_CLAIM = (
    "full text read (arXiv v1, 17 pages). Cited only for what the paper showed: passive vented "
    "Helmholtz-resonator earplugs; the air volume in an ear-sized shell treated as a fixed design budget; "
    "a causality sum rule on the frequency-weighted attenuation; a strict speech-band pass constraint "
    "leaves little protection because hazard and speech spectra overlap; a speech-importance-weighted "
    "speech cost as an alternative price."
)

# 심은 결함: (old, new) 쌍. 사본(pdftotext -layout)의 줄 단위 조각이다.
PLANTS = {
    "tacl": {
        "kind": "contribution overclaim (unsupported novelty/priority claim)",
        "location": "§1 Introduction, contributions list, item (3)",
        "repl": [("for these confusions; (3) cue weights of three Whis-",
                  "for these confusions; (3) the first cue weights of three Whis-")],
        "why": "No evidence or citation supports priority ('the first'); the paper itself reviews "
               "probing of phonetic information in speech models (§2.2).",
    },
    "phon": {
        "kind": "phonetic terminology/fact error (fortis for lenis)",
        "location": "§3.4 Alignment and acoustic measurement, the four literature patterns",
        "repl": [("stops by onset F0, and voicing during closure for le-",
                  "stops by onset F0, and voicing during closure for for-"),
                 ("nis stops between voiced sounds. All four were re-",
                  "tis stops between voiced sounds. All four were re-")],
        "why": "Intervocalic closure voicing is a property of Korean lenis stops (stated in §2.1); "
               "fortis stops are not voiced during closure between voiced sounds.",
    },
    # recalc 는 build 때 표본에서 고른다(아래 choose_recalc_plant)
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def redact(s: str) -> tuple[str, int]:
    n = 0
    for pat, rep in REDACT:
        s, k = pat.subn(rep, s)
        n += k
    return s, n


def walk_redact(o, counter):
    if isinstance(o, dict):
        return {k: walk_redact(v, counter) for k, v in o.items()}
    if isinstance(o, list):
        return [walk_redact(v, counter) for v in o]
    if isinstance(o, str):
        s, n = redact(o)
        counter["strings_redacted"] += 1 if n else 0
        counter["redactions"] += n
        return s
    return o


def numeric_leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from numeric_leaves(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from numeric_leaves(v, f"{path}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, o


def pdf_text() -> str:
    r = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True, check=True)
    return r.stdout.decode("utf-8")


def used_macros() -> list[str]:
    seen, out = set(), []
    for line in (ROOT / "reports/v8_macro_usage.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| [^|]+ \| \\([A-Za-z]+) \|", line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(m.group(1))
    return out


def stratified_sample(rows, n, rng):
    by = {}
    for r in rows:
        by.setdefault(r["status"], []).append(r)
    total = len(rows)
    quota = {s: max(1, round(n * len(v) / total)) for s, v in by.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(by, key=lambda s: len(by[s]) - quota[s])] += 1
    pick = []
    for s in sorted(by):
        pick += rng.sample(by[s], quota[s])
    rng.shuffle(pick)
    return pick, quota


def token_hits(text: str, val: str) -> int:
    return len(re.findall(r"(?<![\d.])" + re.escape(val) + r"(?![\d])", text))


def choose_recalc_plant(sample, text, rng):
    """표본 가운데 사본에 정확히 한 번 나오고 소수 두 자리 이상인 값 하나를 골라 끝자리를 바꾼다."""
    cands = []
    for i, r in enumerate(sample):
        v = r["value"]
        if re.fullmatch(r"[+-]?\d+\.\d{2,}", v) and token_hits(text, v) == 1:
            cands.append((i, r))
    order = cands[:]
    rng.shuffle(order)
    found = None
    for i, r in order:
        v = r["value"]
        last = int(v[-1])
        for off in (3, -3, 2, -2, 4, -4):
            if 0 <= last + off <= 9:
                new = v[:-1] + str(last + off)
                if token_hits(text, new) == 0:  # 바꾼 값이 원고 다른 곳에 이미 있으면 다음
                    found = (i, r, v, new)
                    break
        if found:
            break
    if not found:
        raise SystemExit("심을 수 있는 후보가 없다")
    i, r, v, new = found
    # 줄 단위 조각으로 저장(사본 안의 위치 확인용)
    line = next(ln for ln in text.splitlines() if token_hits(ln, v) == 1)
    new_line = re.sub(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", new, line, count=1)
    return {
        "kind": "number changed so it no longer matches the source data",
        "location": f"target row r{i + 1:02d} (see answer key)",
        "repl": [(line, new_line)],
        "why": f"paper value {v} (macro {r['macro']}, {r['source']} {r['key']}) printed as {new}.",
    }, cands


def write_secret(role, plant):
    p = SECRET_DIR / f"phase9_{role}_planted_secret.txt"
    body = {
        "note": "V9 심은 결함(검토 뒤 공개). 실제 원고(paper/*.tex·main.pdf)에는 넣지 않는다. "
                "materialize 모드가 검토용 사본에만 적용한다.",
        "role": role, **plant,
    }
    p.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (SECRET_DIR / f"phase9_{role}_planted_secret.sha256.txt").write_text(f"{sha256(p)}\n", encoding="utf-8")
    return p


def leak_scan(d: Path):
    res = {}
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.suffix in {".txt", ".csv", ".json", ".md"}:
            c = Counter(m.group(0).lower() for m in LEAK_PAT.finditer(f.read_text(encoding="utf-8")))
            if c:
                res[str(f.relative_to(OUT))] = dict(c)
    return res


def build():
    if OUT.exists():
        raise SystemExit(f"{OUT} 가 이미 있다. 다시 만들려면 먼저 mv {OUT} {OUT}.bak-<시각>")
    rng = random.Random(SEED)
    text = pdf_text()
    manifest = {"pdf": "paper/main.pdf", "pdf_sha256": sha256(PDF), "seed": SEED,
                "generator": "scripts/v2/v9_review_inputs.py build", "roles": {}}

    # ① TACL/ARR
    d = OUT / "tacl"
    d.mkdir(parents=True)
    (d / "paper_text.txt").write_text(text, encoding="utf-8")
    rows = list(csv.DictReader((ROOT / "paper/claims_v2.csv").open(encoding="utf-8")))
    nred = 0
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    for r in rows:
        r2 = dict(r)
        r2["definition"], k = redact(r["definition"])
        nred += k
        w.writerow(r2)
    (d / "claims_v2.csv").write_text(buf.getvalue(), encoding="utf-8")
    manifest["roles"]["tacl"] = {"files": ["paper_text.txt", "claims_v2.csv"],
                                 "claims_rows": len(rows), "definition_redactions": nred,
                                 "excluded": ["CHANGELOG_revision.md (see D-V9-3)", "brief", "decisions.md",
                                              "HANDOFF", "reports/v8_*_audit.md"]}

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
    w = csv.DictWriter(buf, fieldnames=REF_COLS, lineterminator="\n")
    w.writeheader()
    nref = 0
    for r in refs:
        if r["key"] not in cited:
            continue
        r2 = {c: r[c] for c in REF_COLS}
        if r["key"] == "hwang2026causal":
            r2["claim_used"] = HWANG_CLAIM
        for c in REF_COLS:
            r2[c], _ = redact(r2[c])
        w.writerow(r2)
        nref += 1
    (d / "refs_cited.csv").write_text(buf.getvalue(), encoding="utf-8")
    for name, src in FIGS.items():
        stem = d / name[:-4]
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(ROOT / src), str(stem)], check=True)
    manifest["roles"]["phon"] = {"files": ["paper_text.txt", "refs_cited.csv", *FIGS],
                                 "refs_rows": nref, "figures_from": FIGS,
                                 "hwang2026causal_claim_used": "replaced by English summary of D-V8-1 items 1,2,5,6"}

    # ③ 재계산
    d = OUT / "recalc"
    (d / "data").mkdir(parents=True)
    (d / "paper_text.txt").write_text(text, encoding="utf-8")
    used = set(used_macros())
    # 앞 행에 기대는 짧은 정의(«upper 95% CI …», «same difference …»)는 앞의 점추정 행 정의를 붙인다
    ctx = {}
    prev = ""
    for r in rows:
        dfn = r["definition"]
        if re.match(r"(lower|upper|same)\b", dfn, re.I) and prev:
            ctx[r["macro"]] = f"{dfn} [of: {prev}]"
        else:
            prev = dfn
            ctx[r["macro"]] = dfn
    # 숫자가 아닌 식별자(커밋 해시·날짜, unit=id)는 재계산 대상이 아니다
    pool = [r for r in rows if r["macro"] in used and r["unit"] != "id"
            and re.fullmatch(r"(\$-\$|[+-])?[\d,]*\.?\d+", r["value"])]
    sample, quota = stratified_sample(pool, N_RECALC, rng)
    srcs = sorted({r["source"] for r in rows if r["source"] != "results/v2/stats/v8_paper_alias.json"})
    jstat = Counter()
    for s in srcs:
        o = json.loads((ROOT / s).read_text(encoding="utf-8"))
        o2 = walk_redact(o, jstat)
        assert list(numeric_leaves(o)) == list(numeric_leaves(o2)), s
        dst = d / "data" / s
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(o2, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "status", "unit", "definition"])
    key_rows = []
    for i, r in enumerate(sample):
        dfn, _ = redact(ctx[r["macro"]])
        w.writerow([f"r{i + 1:02d}", r["status"], r["unit"], dfn])
        key_rows.append([f"r{i + 1:02d}", r["macro"], r["value"], r["scale"], r["source"], r["key"]])
    (d / "targets.csv").write_text(buf.getvalue(), encoding="utf-8")
    kb = io.StringIO()
    kw = csv.writer(kb, lineterminator="\n")
    kw.writerow(["id", "macro", "value", "scale", "source", "key"])
    kw.writerows(key_rows)
    (SECRET_DIR / "phase9_recalc_answer_key.csv").write_text(kb.getvalue(), encoding="utf-8")
    plant, cands = choose_recalc_plant(sample, text, rng)
    PLANTS["recalc"] = plant
    manifest["roles"]["recalc"] = {
        "files": ["paper_text.txt", "targets.csv", f"data/ ({len(srcs)} JSON)"],
        "population": f"{len(pool)} numeric macros used in the manuscript "
                      f"(reports/v8_macro_usage.md {len(used)} minus identifiers/non-numeric)",
        "sample": N_RECALC, "quota_by_status": quota,
        "excluded_sources": ["results/v2/stats/v8_paper_alias.json (sum/alias map = answer sheet)"],
        "json_redaction": dict(jstat), "numeric_leaves_identical": True,
        "alias_rows_in_sample": sum(r["source"].endswith("v8_paper_alias.json") for r in sample),
        "plant_candidates": len(cands),
        "answer_key": "review/v2/phase9_recalc_answer_key.csv (not given to the reviewer)",
    }

    # 심은 결함: 비밀 + sha, 그리고 적용 가능성 확인
    for role, plant in PLANTS.items():
        for old, _new in plant["repl"]:
            assert text.count(old) == 1, (role, old, text.count(old))
        write_secret(role, plant)

    manifest["leak_scan"] = leak_scan(OUT)
    manifest["sha256"] = {str(f.relative_to(OUT)): sha256(f) for f in sorted(OUT.rglob("*")) if f.is_file()}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, ensure_ascii=False, indent=1))


def materialize(role: str, dest: Path):
    src = OUT / role
    assert src.is_dir(), src
    dest.mkdir(parents=True, exist_ok=False)
    for f in src.rglob("*"):
        if f.is_file():
            t = dest / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    secret = json.loads((SECRET_DIR / f"phase9_{role}_planted_secret.txt").read_text(encoding="utf-8"))
    assert sha256(SECRET_DIR / f"phase9_{role}_planted_secret.txt") == \
        (SECRET_DIR / f"phase9_{role}_planted_secret.sha256.txt").read_text().strip()
    p = dest / "paper_text.txt"
    t = p.read_text(encoding="utf-8")
    for old, new in secret["repl"]:
        assert t.count(old) == 1, (role, old)
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")
    print(f"materialized {role} -> {dest} ({len(secret['repl'])} replacement(s))")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
    elif sys.argv[1:2] == ["materialize"] and len(sys.argv) == 4:
        materialize(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
