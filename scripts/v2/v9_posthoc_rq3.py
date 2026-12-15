#!/usr/bin/env python3
"""V9 사후 분석 A1·A2 (reports/v9_posthoc_plan.md, 계획 커밋 caea4a2). 지위 post_hoc.

A0 점검: 확증 주 분석(mixed_intercept, B=2000, 시드 20261126)을 다시 돌려 rq3_summary.json 과 같은지 assert.
A1 : 목표 VOT 25 ms 뺀 판(A1a), 25·100 ms 뺀 판(A1b). 같은 단계·같은 부트스트랩.
A2 : VOT 척도 SD 를 바꾼 w_F0 (β_VOT × SD′/22.8, A0 부트스트랩 β 쌍에 정확 변환) + 이상적 관찰자 w′.
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v9_posthoc_rq3.py [--workers 12]
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics as st  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase3_analyze as p3  # noqa: E402

ROOT = p3.ROOT
OUT = os.path.join(ROOT, "results/v2/stats/v9_posthoc_rq3.json")
STAGE, B = "mixed_intercept", 2000
PLAN_COMMIT = "caea4a2"
D_F0 = 2.367  # prereg/v2_phase3.md 91행


def summarize(point, boots):
    ok = [r for r in boots if r["ok"]]
    w = [p3.wf0(r["beta"]) for r in ok]
    return dict(w_f0=round(p3.wf0(point["beta"]), 4), w_f0_ci=p3.ci(w), boot_ok=len(ok), boot_B=len(boots),
                share_boot_le_05_desc=round((sum(x <= 0.5 for x in w) + 1) / (len(ok) + 1), 6),
                vot_coef=round(point["beta"]["vot_n"], 4), f0_coef=round(point["beta"]["f0_n"], 4))


def run_variant(pool, rows_by_model, workers):
    point = {m: p3.fit(rows, STAGE) for m, rows in rows_by_model.items()}
    assert all(r["ok"] for r in point.values()), point
    boots, n_units = p3.bootstrap(pool, rows_by_model, STAGE, B, workers=workers)
    return point, boots, n_units


def pooled_sd(a, b):
    n1, n2 = len(a), len(b)
    return math.sqrt(((n1 - 1) * st.variance(a) + (n2 - 1) * st.variance(b)) / (n1 + n2 - 2))


def scale_tokens():
    rows = []
    for r in csv.DictReader(open(os.path.join(ROOT, "results/v2/phase2/cachefix_ext/tokens.csv"), encoding="utf-8")):
        if (r["split"] in ("dev", "train") and r["position"] == "initial_after_pause" and not r["exclude_reason"]
                and r["category"] in ("lenis", "aspirated") and r["vot_landmark_ms"] and r["f0_onset_w1_hz"]):
            rows.append(r)
    assert len(rows) == 868, len(rows)
    return rows


def sd_variant(rows, col, stops_only):
    sel = [r for r in rows if not (stops_only and r["phone"].startswith("tɕ"))]
    by = {c: [float(r[col]) for r in sel if r["category"] == c and r[col] not in ("", "None")] for c in ("lenis", "aspirated")}
    sd = pooled_sd(by["lenis"], by["aspirated"])
    dvot = abs(st.median(by["aspirated"]) - st.median(by["lenis"])) / sd
    return dict(measure=col, stops_only=stops_only, n_lenis=len(by["lenis"]), n_aspirated=len(by["aspirated"]),
                pooled_within_sd_ms=round(sd, 3), d_vot=round(dvot, 4), w_ideal=round(D_F0 / (D_F0 + dvot), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    rows = {m: p3.load(m, "confirm") for m in p3.MODELS}
    summ = json.load(open(os.path.join(ROOT, "results/v2/stats/rq3_summary.json"), encoding="utf-8"))
    out = dict(command=".venv/bin/python scripts/v2/v9_posthoc_rq3.py", git_commit=p3.git_head(), analysis_status="post_hoc",
               plan="reports/v9_posthoc_plan.md", plan_commit=PLAN_COMMIT, stage=STAGE, boot_B=B, seed=p3.SEED,
               scale_main=dict(vot_ms_per_unit=p3.VOT_SD, f0_st_per_unit=p3.F0_SD))
    with Pool(a.workers) as pool:
        # A0 주 분석 재현
        point0, boots0, _ = run_variant(pool, rows, a.workers)
        a0 = {}
        for m in p3.MODELS:
            s = summarize(point0[m], boots0[m])
            pub = summ["models"][m]
            assert s["w_f0"] == pub["w_f0"] and s["w_f0_ci"] == pub["w_f0_ci"], (m, s, pub["w_f0"], pub["w_f0_ci"])
            a0[m] = s
        out["A0_main_reproduced"] = a0
        print("A0 ok", {m: a0[m]["w_f0"] for m in a0}, round(time.time() - t0), "s", flush=True)
        # A1
        for name, drop in (("A1a_drop_25ms", {25}), ("A1b_drop_25_100ms", {25, 100})):
            rv = {m: [r for r in rs if r["tv"] not in drop] for m, rs in rows.items()}
            pt, bt, _ = run_variant(pool, rv, a.workers)
            out[name] = dict(dropped_target_vot_ms=sorted(drop),
                             models={m: dict(summarize(pt[m], bt[m]), n_stimuli=len(rv[m])) for m in p3.MODELS})
            print(name, {m: out[name]["models"][m]["w_f0"] for m in p3.MODELS}, round(time.time() - t0), "s", flush=True)
    # A2 (A0 부트스트랩 β 쌍 정확 변환)
    toks = scale_tokens()
    base = sd_variant(toks, "vot_landmark_ms", False)
    assert abs(base["pooled_within_sd_ms"] - 22.8) < 0.05, base
    out["A2_scale_check_main"] = base
    a2 = {}
    for name, col, so in (("A2a_autovot", "vot_autovot_ms", False), ("A2b_landmark_stops_only", "vot_landmark_ms", True),
                          ("A2c_autovot_stops_only", "vot_autovot_ms", True)):
        v = sd_variant(toks, col, so)
        k = v["pooled_within_sd_ms"] / p3.VOT_SD
        res = {}
        for m in p3.MODELS:
            def tr(beta, k=k):
                return dict(vot_n=beta["vot_n"] * k, f0_n=beta["f0_n"])
            pt = dict(ok=True, beta=tr(point0[m]["beta"]))
            bt = [dict(ok=True, beta=tr(r["beta"])) if r["ok"] else r for r in boots0[m]]
            res[m] = summarize(pt, bt)
        a2[name] = dict(v, factor_on_beta_vot=round(k, 4), models=res)
    out["A2_scale"] = a2
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else "…") for k, v in out.items()}, ensure_ascii=False))
    for name, v in a2.items():
        print(name, v["pooled_within_sd_ms"], v["w_ideal"], {m: (v["models"][m]["w_f0"], v["models"][m]["w_f0_ci"]) for m in p3.MODELS})


if __name__ == "__main__":
    main()
