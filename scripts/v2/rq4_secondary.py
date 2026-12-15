#!/usr/bin/env python3
"""V6 학습 뒤 (turn 126): prereg/v2_amend_4.md §2.2 2차 기술 분석 + §2.1 기제 점검 요약. 판정어·p 값 없음.

§2.2 2차: 확증 크기 실행의 마지막 체크포인트 counts(test/counts_last/<run>__<층>.jsonl)로 K1s K1c K2s K2c K3s K3c 6개를
  층 합산·시드 평균으로 rq4_stats.py 의 같은 함수(utt_means·clusters·rel_red·boot_ci·jack_ci)로 계산한다.
  출력은 상대 감소 점추정과 «기술 CI»(부트스트랩·묶음 잭나이프 중 넓은 쪽)뿐. signflip_p·graph_procedure·verdict_sentence 는 부르지 않는다.
  K3 은 «K1 과 무관하게 계산한 기술값»이라고 적는다. 층별·크기별·데이터셋별 2차 값은 내지 않는다.
§2.1 기제 점검: runs/<run>/aux_mechanism.json(aux·aux_shuf 모든 실행)을 모아, 확증 크기 aux 실행의 확증 체크포인트
  «보조 CE − 사전분포 CE» 시드 평균·시드별 값과, 발동 조건(시드 평균 보조 CE > 사전분포 CE)을 적는다. 문장 붙이기는 원고 단계에서
  rq4_stats.py 판정(K1 기각 여부)과 함께 한다(이 파일은 조건 값만).
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/rq4_secondary.py [--counts-dir … --runs-dir … --out … --split dev]  (기본은 test)
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
import rq4_stats as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-dir", default="results/v2/finetune/test/counts_last")
    ap.add_argument("--runs-dir", default="results/v2/finetune/runs")
    ap.add_argument("--out", default="results/v2/finetune/stats/rq4_secondary_last_ckpt.json")
    ap.add_argument("--size", default="")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    if a.split == "dev" and not os.path.realpath(out).startswith(os.path.realpath(os.path.join(ROOT, "results", "v2", "phase5_pilot", "v6_post_test")) + os.sep):
        sys.exit("dev 시험 출력은 v6_post_test 아래만")
    pl = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json"), encoding="utf-8"))
    size = a.size or pl["plan"]["confirm_size"].split()[0]
    runs = S.load_counts(os.path.join(ROOT, a.counts_dir))
    rng = np.random.default_rng(S.SEED)
    layers = ("clean", "noisy")
    sec = {}
    for kname, (A_, B_) in S.CONTRASTS.items():
        for mk, key in S.METRICS.items():
            h = kname + mk
            ua, ub = S.utt_means(runs, A_, size, layers, key), S.utt_means(runs, B_, size, layers, key)
            if ua is None or ub is None:
                sec[h] = dict(status="조건 없음")
                continue
            keys, ds, M = S.clusters(ua, ub)
            est, ra, rb = S.rel_red(M)
            bci = S.boot_ci(M, ds, rng)
            jci, G = S.jack_ci(M, ds, keys)
            lo = min(x for x in (bci[0], jci[0]) if x is not None)
            hi = max(x for x in (bci[1], jci[1]) if x is not None)
            sec[h] = dict(A=A_, B=B_, metric=key, rate_A=ra, rate_B=rb, rel_reduction=est, descriptive_ci=[lo, hi], boot95=bci, jack95=jci,
                          n_clusters=len(keys), seeds_A=len(runs.get((A_, size, "clean"), {})), seeds_B=len(runs.get((B_, size, "clean"), {})),
                          note=("K1 과 무관하게 계산한 기술값(확증에서는 K1 기각 때만 검정)" if kname == "K3" else None))
    mech = []
    for p in sorted(glob.glob(os.path.join(ROOT, a.runs_dir, "*", "aux_mechanism.json"))):
        d = json.load(open(p, encoding="utf-8"))
        cf = json.load(open(os.path.join(os.path.dirname(p), "config_used.json"), encoding="utf-8"))
        dc = json.load(open(os.path.join(os.path.dirname(p), "dev_check.json"), encoding="utf-8"))
        sel = (d.get("selected") or {}).get("aux_eval") or {}
        last = (d.get("last") or {}).get("aux_eval") or {}
        mech.append(dict(run=d["run"], condition=cf["condition"], size=cf["size"], seed=cf["seed"], excluded=dc["excluded"],
                         selected_step=d["selected"]["step"], selected_ce=sel.get("target", {}).get("ce"),
                         prior_ce=sel.get("target", {}).get("prior_entropy_ce"), selected_ce_minus_prior=d.get("selected_ce_minus_prior"),
                         selected_recall=sel.get("target", {}).get("recall"), selected_acc=sel.get("target", {}).get("acc"),
                         majority_acc=sel.get("target", {}).get("majority_acc"),
                         last_ce=last.get("target", {}).get("ce"), last_recall=last.get("target", {}).get("recall"),
                         step0_ce=((d.get("step0") or {}).get("target") or {}).get("ce")))
    conf_aux = [m for m in mech if m["condition"] == "aux" and m["size"] == size and not m["excluded"] and m["selected_ce_minus_prior"] is not None]
    summ = None
    if conf_aux:
        v = [m["selected_ce_minus_prior"] for m in conf_aux]
        summ = dict(size=size, n_seeds=len(v), by_seed={m["run"]: m["selected_ce_minus_prior"] for m in conf_aux}, seed_mean=float(np.mean(v)),
                    selected_ce_seed_mean=float(np.mean([m["selected_ce"] for m in conf_aux])),
                    prior_ce_seed_mean=float(np.mean([m["prior_ce"] for m in conf_aux])),
                    trigger=bool(np.mean(v) > 0),
                    rule="amend_4 §2.1: 시드 평균 보조 CE > 사전분포 CE 면 K1 결과 문장에 «이 학습 일정에서 검출 안 됨»(K1 미기각) 또는 «범주 학습으로 설명할 근거 없음»(K1 기각)을 붙인다")
    res = dict(secondary=sec, size=size, split=a.split, mechanism_runs=mech, mechanism_summary=summ,
               scope="amend_4 §2.2: 확증 크기·층 합산·K1~K3 6개·시드 평균만. p 값·그래프 절차·판정 문장 없음. 판정어를 붙이지 않는다",
               command=" ".join(sys.argv).replace(ROOT + "/", ""),
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(os.path.relpath(out, ROOT), {k: (round(v["rel_reduction"], 3) if "rel_reduction" in v else v["status"]) for k, v in sec.items()},
          "mech", len(mech), summ and summ["trigger"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
