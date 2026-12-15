#!/usr/bin/env python3
"""V6 학습 뒤 2단계 (turn 126): 실행마다 metrics.json — D-V6-2, prereg/v2_phase4.md §5.

정의(D-V6-2): 그 실행의 확증 체크포인트(best.pt) test 전사(test/hyp/<run>__{clean,noisy}.jsonl)를
  scripts/v2/rq4_stats.py count(정렬 E, 표기 관행 목록 — V1 과 같은 코드)로 발화마다 센 뒤 clean+noisy 두 층을 합산한다.
    cer             = Σ D1 / Σ N                         (공백 포함 편집 ÷ 정답 길이, textnorm M3)
    confusion_rate  = Σ ser / Σ opp_sp                   (M_s: 계열 혼동 ÷ 철자판 기회)
    coda_error_rate = Σ coda_sub / Σ opp_coda            (M_c: 종성 교체 ÷ 종성 있는 정답 음절)
  층별 값·분자·분모·표면판(ser_ac/opp_sf)은 기술로 같이 둔다. gpu_hours·wired_peak_gb 는 runs/<run>/train_summary.json(학습).
  마지막 체크포인트(hyp_last) 값은 metrics.json 에 넣지 않는다(amend_4 §2.2 보고 범위). counts_last/ 만 만든다.
출력: test/counts/<run>__<층>.jsonl(rq4_stats.py stats 입력 이름 규칙), test/counts_last/…, runs/<run>/metrics.json,
      zeroshot 은 results/v2/finetune/zeroshot/metrics.json.
시험: --dry-run --hyp-dir <v6_post_test 아래> --out-dir <v6_post_test 아래> --split dev (test 경로를 쓰지 않는다)
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq4_metrics.py            (test, 게이트 통과·디코딩 끝난 뒤)
"""
import argparse, glob, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
FT = os.path.join(ROOT, "results", "v2", "finetune")
TEST = os.path.join(FT, "test")
POST_TEST = os.path.join(ROOT, "results", "v2", "phase5_pilot", "v6_post_test")
KEYS = ("ser", "opp_sp", "ser_ac", "opp_sf", "coda_sub", "opp_coda", "D1", "N")


def inside(p, d):
    p, d = os.path.realpath(p), os.path.realpath(d)
    return p == d or p.startswith(d + os.sep)


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def summarize(count_files):
    tot = {k: 0 for k in KEYS}
    by = {}
    n_utt = 0
    for layer, p in count_files.items():
        s = {k: 0 for k in KEYS}
        n = 0
        for r in map(json.loads, open(p, encoding="utf-8")):
            n += 1
            for k in KEYS:
                s[k] += r[k]
        by[layer] = dict(s, n_utts=n, cer=s["D1"] / s["N"], confusion_rate=s["ser"] / s["opp_sp"] if s["opp_sp"] else None,
                         coda_error_rate=s["coda_sub"] / s["opp_coda"] if s["opp_coda"] else None,
                         surface_confusion_rate=s["ser_ac"] / s["opp_sf"] if s["opp_sf"] else None)
        n_utt += n
        for k in KEYS:
            tot[k] += s[k]
    return tot, by, n_utt


def metrics_for(name, hyp_dir, cnt_dir, split, train_summary, out_json, ckpt_note):
    import rq4_stats as S
    cf = {}
    for layer in ("clean", "noisy"):
        hp = os.path.join(hyp_dir, f"{name}__{layer}.jsonl")
        cp = os.path.join(cnt_dir, f"{name}__{layer}.jsonl")
        if not os.path.isfile(cp):
            S.count(hp, cp)
        cf[layer] = cp
    tot, by, n = summarize(cf)
    ts = json.load(open(train_summary, encoding="utf-8")) if train_summary and os.path.isfile(train_summary) else {}
    m = dict(run=name, split=split, strata="clean+noisy", checkpoint=ckpt_note,
             cer=tot["D1"] / tot["N"], confusion_rate=tot["ser"] / tot["opp_sp"], coda_error_rate=tot["coda_sub"] / tot["opp_coda"],
             surface_confusion_rate=tot["ser_ac"] / tot["opp_sf"], counts=tot, n_utts_both_layers=n, by_layer=by,
             gpu_hours=ts.get("gpu_hours"), wired_peak_gb=ts.get("wired_peak_gb"),
             definition="D-V6-2: cer = ΣD1/ΣN, confusion_rate = M_s = Σser/Σopp_sp, coda_error_rate = M_c = Σcoda_sub/Σopp_coda, 두 층 합산(rq4_stats.py count)",
             units="비율(0~1). 백분율 아님", count_files={k: os.path.relpath(v, ROOT) for k, v in cf.items()},
             command=" ".join(sys.argv).replace(ROOT + "/", ""), git_commit=git_head(), made=time.strftime("%F %T"))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(m, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--hyp-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--names", nargs="*", default=None)
    a = ap.parse_args()
    if a.dry_run:
        if a.split != "dev":
            sys.exit("dry-run 은 --split dev")
        hd, od = (os.path.join(ROOT, x) for x in (a.hyp_dir, a.out_dir))
        for d in (hd, od):
            if not inside(d, POST_TEST) or inside(d, TEST):
                sys.exit("dry-run 경로는 results/v2/phase5_pilot/v6_post_test/ 아래만")
        cd = os.path.join(od, "counts")
        os.makedirs(cd, exist_ok=True)
        names = a.names or sorted({os.path.basename(p).rsplit("__", 1)[0] for p in glob.glob(os.path.join(hd, "*__clean.jsonl"))})
        for n in names:
            m = metrics_for(n, hd, cd, "dev", "", os.path.join(od, n, "metrics.json"), "dry-run(V5 체크포인트, dev 일부)")
            print(n, {k: round(m[k], 5) for k in ("cer", "confusion_rate", "coda_error_rate")}, m["counts"])
        return 0
    if a.split != "test":
        sys.exit("실제 실행은 test")
    import rq4_test_decode as TD
    ok, rep = TD.gate()
    if not ok:
        sys.exit("게이트 실패: " + "; ".join(rep["fails"][:3]))
    pl = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json"), encoding="utf-8"))
    confirm = pl["plan"]["confirm_size"].split()[0]
    cd, cdl = os.path.join(TEST, "counts"), os.path.join(TEST, "counts_last")
    os.makedirs(cd, exist_ok=True)
    os.makedirs(cdl, exist_ok=True)
    metrics_for("zeroshot__0h__s0", os.path.join(TEST, "hyp"), cd, "test", "", os.path.join(FT, "zeroshot", "metrics.json"), "zeroshot(학습 없음)")
    for r in rep["included_runs"]:
        rd = os.path.join(FT, "runs", r["name"])
        m = metrics_for(r["name"], os.path.join(TEST, "hyp"), cd, "test", os.path.join(rd, "train_summary.json"), os.path.join(rd, "metrics.json"),
                        f"confirm(best.pt = {r['best']})")
        print(r["name"], {k: round(m[k], 6) for k in ("cer", "confusion_rate", "coda_error_rate")})
        if r["size"] == confirm:
            import rq4_stats as S
            for layer in ("clean", "noisy"):
                cp = os.path.join(cdl, f"{r['name']}__{layer}.jsonl")
                if not os.path.isfile(cp):
                    S.count(os.path.join(TEST, "hyp_last", f"{r['name']}__{layer}.jsonl"), cp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
