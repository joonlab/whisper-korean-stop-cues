#!/usr/bin/env python3
"""final_public_staging.py — 공개 저장소 후보(정리본)를 로컬 폴더에 만든다. 원격·push 는 하지 않는다.

usage: /usr/bin/python3 scripts/v2/final_public_staging.py <out_dir> <reads.txt>
  out_dir   : 새 폴더(이미 있으면 멈춘다. 지우지 않는다)
  reads.txt : «저장된 출력 → 숫자·표·그림» 파이프라인이 실제로 연 파일 목록(감사 훅 추적, 레포 기준 상대경로)

근거: 60_건휘수정본/20261215/GH_final_20261215/CLAUDE_CODE_FINAL.md §8 «넣을 것·넣지 않을 것»
하는 일
  1. 넣을 것: scripts/v2(.py·.sh·.tsv, .bak·__pycache__ 제외), prereg/, 사전등록 해시·이탈 기록(reports/ 3개),
     파이프라인 입력(reads.txt 의 results/·reports/), 그 출력(paper/numbers_v2.tex·claims_v2.csv·tables_v2,
     figures/v2/v7_F*.pdf, results/v2/stats 의 생성 JSON), RQ3 자극 목록·측정, 원고 소스(paper/), 환경 파일.
  2. 계획 커밋 시점의 사전등록 문서 원문을 prereg_at_commit/<commit>/ 에 git show 로 꺼내 두고 sha256 대응표(HASHES.md)를 만든다.
  3. 텍스트 파일 안의 레포 절대경로를 '.' 로, 홈 경로를 '~' 로 바꾼다(개인 경로 제외). 바꾼 파일·줄 수를 STAGING_LOG.md 에.
  4. 전체 파일 sha256 을 MANIFEST.sha256 에.
넣지 않는 것: API 키·.env·keys 파일, 원 코퍼스 음성·원문 전사, llm_logs·costs.jsonl, 캐시, 체크포인트, 30_과정기록·_relay·20_감독 등 작업 기록.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HOME = os.path.expanduser("~")

PLAN_COMMITS = [  # (매크로, 짧은 해시, 문서)
    ("PlanCommit / PlanAcousticCommit", "f358ebc", ["prereg/v2_phase2_test.md", "prereg/v2_phase3.md", "prereg/v2_phase4.md"]),
    ("AmendOneCommit", "e4a2af4", ["prereg/v2_amend_1.md"]),
    ("AmendTwoCommit", "9d6165f", ["prereg/v2_amend_2.md"]),
    ("AmendThreeCommit", "5caa706", ["prereg/v2_amend_3.md"]),
    ("AmendFourCommit", "0e60432", ["prereg/v2_amend_4.md"]),
    ("AmendFiveCommit", "5c2e39b", ["prereg/v2_amend_5.md"]),
    ("PostHocPlanCommit", "4840162", ["reports/phase5_plan.md"]),
    ("ReviewPlanCommit", "caea4a2", ["reports/v9_posthoc_plan.md"]),
]
EXTRA = [
    "reports/prereg_v2_hashes.md", "reports/prereg_deviations.md", "reports/prereg_test_exposure.md",
    "reports/phase2_plan.md",  # 음향 측정 제외 규칙 §10.4
    "reports/phase5_plan.md", "reports/v9_posthoc_plan.md",  # 사후 분석 계획(현재본; 커밋 시점본은 prereg_at_commit/)
    "requirements.lock.txt",
    "results/v2/phase3/stimuli_manifest.csv",  # RQ3 자극 목록
    "results/v2/phase3/manipulation_check_rev1.json", "results/v2/phase3/cue_weights.json",
    "results/v2/phase2/agreement.json", "results/v2/phase2/summary.json", "results/v2/phase2/test/analysis.json",
]
PAPER = ["main.tex", "numbers_v2.tex", "claims_v2.csv", "refs.bib", "main.bbl", "acl.sty", "acl_natbib.bst", "refs_verified.csv"]
DENY = re.compile(r"(\.bak|__pycache__|llm_logs|costs\.jsonl|\.env$|keys|_not_committed|(^|/)cache(/|$)|\.pt$|\.safetensors$|\.wav$|\.flac$|\.parquet$)")
TEXT_EXT = (".py", ".sh", ".tsv", ".csv", ".json", ".md", ".tex", ".txt", ".bib", ".bbl", ".sty", ".bst", ".cff", ".jsonl")


def git(*a, binary=False):
    r = subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True)
    return r.stdout if binary else r.stdout.decode().strip()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = os.path.abspath(sys.argv[1])
    if os.path.exists(out):
        sys.exit(f"이미 있음: {out}")
    reads = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
    files = set()
    for dp, dn, fn in os.walk(os.path.join(ROOT, "scripts/v2")):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), ROOT)
            if f.endswith((".py", ".sh", ".tsv", ".md")) and not DENY.search(rel):
                files.add(rel)
    for dp, dn, fn in os.walk(os.path.join(ROOT, "prereg")):
        for f in fn:
            files.add(os.path.relpath(os.path.join(dp, f), ROOT))
    files |= {r for r in reads if r.startswith(("results/", "reports/")) and not DENY.search(r)}
    files |= set(EXTRA)
    files |= {"paper/" + p for p in PAPER}
    files |= {"paper/sec/" + f for f in os.listdir(os.path.join(ROOT, "paper/sec"))
              if re.fullmatch(r"0[2-8]_[A-Za-z0-9_]+\.tex|A_appendix\.tex", f)}
    files |= {"paper/tables_v2/" + f for f in os.listdir(os.path.join(ROOT, "paper/tables_v2")) if f.endswith(".tex")}
    files |= {"figures/v2/" + f for f in os.listdir(os.path.join(ROOT, "figures/v2")) if re.fullmatch(r"v7_F\d+_[a-z0-9_]+\.pdf", f)}
    files |= {"results/v2/stats/" + f for f in ("final_derived.json", "rq3_fig_effects.json", "v8_paper_alias.json")}
    files = sorted(f for f in files if not DENY.search(f) and os.path.isfile(os.path.join(ROOT, f)))
    for f in files:
        os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), os.path.join(out, f))

    # 계획 커밋 시점 원문과 해시 대응표
    rows = []
    for macro, short, docs in PLAN_COMMITS:
        full = git("rev-parse", short)
        date = git("show", "-s", "--format=%ci", full)
        for d in docs:
            first = git("log", "--format=%H", "--reverse", "--", d).splitlines()[0]
            blob = git("show", f"{full}:{d}", binary=True)
            dst = os.path.join(out, "prereg_at_commit", short, d)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(blob)
            cur = open(os.path.join(ROOT, d), "rb").read()
            rows.append((macro, short, full, date, d, first == full, sha(blob), sha(cur), sha(blob) == sha(cur)))

    # 개인 경로 치환(텍스트만)
    log = []
    for f in files:
        p = os.path.join(out, f)
        if not f.endswith(TEXT_EXT):
            continue
        s = open(p, encoding="utf-8", errors="surrogateescape").read()
        n = s.count(ROOT) + s.count(HOME)
        if n:
            s2 = s.replace(ROOT, ".").replace(HOME, "~")
            open(p, "w", encoding="utf-8", errors="surrogateescape").write(s2)
            log.append((f, n))

    with open(os.path.join(out, "HASHES.md"), "w", encoding="utf-8") as h:
        h.write("# Pre-registration commits and file hashes\n\n"
                "The paper cites the first commit of each analysis plan (Table 4, Appendix A). This repository is a curated copy "
                "without the original git history, so each plan document is included as it was at that commit "
                "(`prereg_at_commit/<commit>/<path>`), with its SHA-256. The `current` column is the copy in `prereg/` or `reports/`.\n\n"
                "| Macro in paper | Commit | Full hash | Commit date | Document | First commit of document | SHA-256 at commit | SHA-256 current | Same |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            h.write(f"| {r[0]} | {r[1]} | `{r[2]}` | {r[3]} | `{r[4]}` | {'yes' if r[5] else 'no'} | `{r[6][:16]}…` | `{r[7][:16]}…` | {'yes' if r[8] else 'no'} |\n")
    with open(os.path.join(out, "STAGING_LOG.md"), "w", encoding="utf-8") as h:
        h.write(f"# Staging log\n\n- source commit: `{git('rev-parse', 'HEAD')}`\n- files copied: {len(files)}\n"
                f"- plan documents at commit: {len(rows)}\n- files with absolute paths replaced ('.' for repo root, '~' for home): {len(log)}\n\n")
        for f, n in log:
            h.write(f"  - `{f}`: {n}\n")
    man = []
    for dp, dn, fn in os.walk(out):
        for f in fn:
            if f == "MANIFEST.sha256":
                continue
            p = os.path.join(dp, f)
            man.append(f"{sha(open(p, 'rb').read())}  {os.path.relpath(p, out)}")
    open(os.path.join(out, "MANIFEST.sha256"), "w").write("\n".join(sorted(man, key=lambda x: x[66:])) + "\n")
    print(f"copied {len(files)} · plan docs {len(rows)} · path-scrubbed files {len(log)} → {out}")


if __name__ == "__main__":
    main()
