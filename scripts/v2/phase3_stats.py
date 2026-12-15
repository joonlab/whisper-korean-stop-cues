#!/usr/bin/env python3
"""V4 ⑦·⑩ (turn 116 작성): RQ3 통계 — prereg/v2_phase3.md §6·§7 (+ amend_1·amend_2).

pipeline  : develop 채점의 파이프라인 점검 → results/v2/phase3/develop/pipeline_check.json, backend_check_<model>.json
            CPU−MPS |ΔL|(최대·q99), 토큰 수 차, 기준 자극(원 음성·이동 0 재합성)의 L 부호(평음 L<0, 격음 L>0 비율), 극단값,
            자극당 시간과 confirm 예상 시간 → amend_1 §3 규칙으로 confirm 백엔드 판정.
precision : develop 항목으로 주 모형을 적합(§6 수렴 단계·단계 맞추기, 항목 부트스트랩 B=2,000, 시드 20261126)
            → results/v2/phase3/precision_from_develop.json (w_F0 부트스트랩 SD, confirm 항목 수로 환산한 예상 CI 반폭).
            develop 의 β·w_F0 값은 이 파일에만 쓰고 화면에 내지 않는다.
주 모형: L ~ 1 + VOT_n + F0_n + (1 + VOT_n + F0_n | item), statsmodels MixedLM, REML, lbfgs.
  VOT_n = 측정 VOT(ms)/22.8, F0_n = 측정 F0 이동(반음)/1.846 (stimuli_manifest 의 measured_* — 목표값은 쓰지 않는다).
수렴 실패 대체: ① (1 | item) ② OLS L ~ VOT_n + F0_n + item 더미.
  다음 단계로: ConvergenceWarning 이 나되 메시지에 «boundary» 가 없거나, converged=False, 고정효과 공분산이 양정치가 아님.
  사전학습 3모델 중 하나라도 내려가면 셋 다 같은 단계.
부트스트랩: 항목 복원추출(모든 모델에 같은 표본), 같은 단계로 다시 적합, 실패는 세고 빼며, 실패 > 10% 면 묶음째 다음 단계.
w_F0 = |β_F0| / (|β_VOT| + |β_F0|).
usage: /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_stats.py precision
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")   # BLAS 스레드 1개: MixedLM 적합 18 s → 1.2 s(같은 값), 병렬은 프로세스로
import argparse
import csv
import json
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P3 = os.path.join(ROOT, "results", "v2", "phase3")
DEV = os.path.join(P3, "develop")
MODELS = ["whisper-small", "whisper-large-v3", "whisper-large-v3-turbo"]
VOT_SD, F0_SD = 22.8, 1.846
SEED, B = 20261126, 2000
STAGES = ["mixed_slopes", "mixed_intercept", "ols_item_fe"]


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def load(model, backend, split):
    man = {r["stim_id"]: r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))}
    path = os.path.join(DEV, f"scores_{model}_{backend}.csv") if split == "develop" else os.path.join(P3, f"scores_{model}.csv")
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["split"] != split:
            continue
        m = man[r["stim_id"]]
        assert m["excluded"] == "0"
        rows.append(dict(item=r["item_id"], L=float(r["L"]), vot_n=float(m["measured_vot_ms"]) / VOT_SD,
                         f0_n=float(m["measured_f0_st"]) / F0_SD))
    return rows


def arrays(rows):
    items = sorted({r["item"] for r in rows})
    ix = {k: i for i, k in enumerate(items)}
    return (np.array([r["L"] for r in rows]), np.array([r["vot_n"] for r in rows]), np.array([r["f0_n"] for r in rows]),
            np.array([ix[r["item"]] for r in rows]))


def fit(L, v, f, g, stage):
    """→ dict(ok, b_vot, b_f0, why). 사전등록 §6 실패 규칙."""
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    X = np.column_stack([np.ones_like(v), v, f])
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            if stage == "ols_item_fe":
                G = np.zeros((len(g), g.max() + 1))
                G[np.arange(len(g)), g] = 1.0
                res = sm.OLS(L, np.column_stack([v, f, G])).fit()
                b = res.params[:2]
                cov = res.cov_params()[:2, :2]
                conv = True
            else:
                exog_re = X if stage == "mixed_slopes" else X[:, :1]
                md = sm.MixedLM(L, X, groups=g, exog_re=exog_re)
                res = md.fit(reml=True, method="lbfgs")
                b = res.fe_params[1:3]
                cov = res.cov_params()[:3, :3]
                conv = bool(res.converged)
        bad = [str(w.message) for w in wl if issubclass(w.category, ConvergenceWarning) and "boundary" not in str(w.message).lower()]
        try:
            pd_ok = bool(np.all(np.linalg.eigvalsh(np.asarray(cov, dtype=float)) > 0))
        except Exception:  # noqa
            pd_ok = False
        if bad or not conv or not pd_ok:
            return dict(ok=False, why=("warning" if bad else "") + ("|notconv" if not conv else "") + ("|cov_not_pd" if not pd_ok else ""))
        return dict(ok=True, b_vot=float(b[0]), b_f0=float(b[1]))
    except Exception as e:  # noqa
        return dict(ok=False, why=f"exception:{type(e).__name__}")


def wf0(b):
    return abs(b["b_f0"]) / (abs(b["b_vot"]) + abs(b["b_f0"]))


def boot_one(args):
    data, draws, stage = args
    out = []
    for d in draws:
        Ls, vs, fs, gs = [], [], [], []
        for new, it in enumerate(d):
            L, v, f = data[it]
            Ls.append(L)
            vs.append(v)
            fs.append(f)
            gs.append(np.full(len(L), new))
        r = fit(np.concatenate(Ls), np.concatenate(vs), np.concatenate(fs), np.concatenate(gs), stage)
        out.append(r)
    return out


def by_item(rows):
    L, v, f, g = arrays(rows)
    return [(L[g == i], v[g == i], f[g == i]) for i in range(g.max() + 1)]


def cmd_precision(a):
    rows = {m: load(m, "cpu", "develop") for m in MODELS}
    items0 = sorted({r["item"] for r in rows[MODELS[0]]})
    for m in MODELS:
        assert sorted({r["item"] for r in rows[m]}) == items0, "모델마다 develop 항목이 다르다"
    man = list(csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8")))
    n_conf = len({r["item_id"] for r in man if r["split"] == "confirm" and r["excluded"] == "0"})
    n_dev = len(items0)
    # 주 적합과 단계 맞추기(사전학습 3모델)
    point, stage_used = {}, None
    for si, stage in enumerate(STAGES):
        res = {m: fit(*arrays(rows[m]), stage) for m in MODELS}
        point[stage] = res
        if all(r["ok"] for r in res.values()):
            stage_used = si
            break
    if stage_used is None:
        sys.exit("세 단계 모두 실패")
    # 부트스트랩(같은 항목 표본을 모든 모델에)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_dev, size=(B, n_dev))
    data = {m: by_item(rows[m]) for m in MODELS}
    t0 = time.time()
    si = stage_used
    while True:
        stage = STAGES[si]
        chunks = np.array_split(draws, a.workers)
        boots = {}
        with Pool(a.workers) as pool:
            for m in MODELS:
                parts = pool.map(boot_one, [(data[m], c, stage) for c in chunks])
                boots[m] = [r for p in parts for r in p]
        fail = {m: sum(not r["ok"] for r in boots[m]) / B for m in MODELS}
        if max(fail.values()) > 0.10 and si < len(STAGES) - 1:
            si += 1
            continue
        break
    if si != stage_used:   # 부트스트랩 때문에 내려갔으면 점추정도 그 단계로
        point[STAGES[si]] = {m: fit(*arrays(rows[m]), STAGES[si]) for m in MODELS}
    out_models = []
    for m in MODELS:
        ws = np.array([wf0(r) for r in boots[m] if r["ok"]])
        sd = float(np.std(ws, ddof=1))
        lo, hi = np.percentile(ws, [2.5, 97.5])
        scale = np.sqrt(n_dev / n_conf)
        pt = point[STAGES[si]][m]
        out_models.append(dict(
            name=m, stage=STAGES[si], develop_items=n_dev, develop_stimuli=len(rows[m]), confirm_items=n_conf,
            boot_B=B, boot_fail_rate=round(fail[m], 4), w_f0_boot_sd=round(sd, 4),
            develop_ci_halfwidth_percentile=round(float(hi - lo) / 2, 4),
            expected_confirm_ci_halfwidth_normal=round(1.96 * sd * scale, 4),
            expected_confirm_ci_halfwidth_percentile_scaled=round(float(hi - lo) / 2 * scale, 4),
            develop_estimates_not_for_report=dict(b_vot=pt.get("b_vot"), b_f0=pt.get("b_f0"),
                                                  w_f0=None if not pt.get("ok") else round(wf0(pt), 4),
                                                  b_vot_boot_sd=round(float(np.std([r["b_vot"] for r in boots[m] if r["ok"]], ddof=1)), 4),
                                                  b_f0_boot_sd=round(float(np.std([r["b_f0"] for r in boots[m] if r["ok"]], ddof=1)), 4))))
    stage_log = {s_: {m: (r.get("why") or "ok") for m, r in point[s_].items()} for s_ in point}
    res = dict(command=".venv/bin/python scripts/v2/phase3_stats.py precision", git_commit=git_head(),
               note="develop 값(develop_estimates_not_for_report)은 보고서 본문 결론에 쓰지 않는다(지시문 turn 116). 정밀도 환산은 반폭 ∝ 1/√(항목 수) 가정.",
               scale=dict(vot_ms_per_unit=VOT_SD, f0_st_per_unit=F0_SD), seed=SEED, stage_attempts=stage_log,
               stage_used=STAGES[si], boot_seconds=round(time.time() - t0, 1), models=out_models)
    json.dump(res, open(os.path.join(P3, "precision_from_develop.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for mm in out_models:   # 화면에는 정밀도만
        print(mm["name"], mm["stage"], "fail", mm["boot_fail_rate"], "w_F0 boot SD", mm["w_f0_boot_sd"],
              "예상 confirm CI 반폭", mm["expected_confirm_ci_halfwidth_normal"])


def q(v, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    return {f"q{p}": round(float(np.percentile(v, p)), 6) for p in qs} | dict(n=int(len(v))) if len(v) else dict(n=0)


def cmd_pipeline(a):
    runs = [json.loads(l) for l in open(os.path.join(P3, "score_runs.jsonl"), encoding="utf-8")]
    man = list(csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8")))
    n_conf_stim = sum(1 for r in man if r["split"] == "confirm" and r["excluded"] == "0")
    out = dict(command=".venv/bin/python scripts/v2/phase3_stats.py pipeline", git_commit=git_head(), confirm_stimuli=n_conf_stim, models={})
    for m in MODELS:
        S = {}
        for be in ("cpu", "mps"):
            p = os.path.join(DEV, f"scores_{m}_{be}.csv")
            S[be] = {r["stim_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))} if os.path.exists(p) else {}
        R = {}
        for be in ("cpu", "mps"):
            p = os.path.join(DEV, f"ref_scores_{m}_{be}.csv")
            R[be] = list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []
        common = sorted(set(S["cpu"]) & set(S["mps"]))
        dL = [abs(float(S["cpu"][k]["L"]) - float(S["mps"][k]["L"])) for k in common]
        cpu = list(S["cpu"].values())
        Ls = [float(r["L"]) for r in cpu]
        tok = [int(r["ntok_diff"]) for r in cpu]
        ref = {}
        for kind in ("original", "resynth0"):
            for cat in ("lenis", "aspirated"):
                v = [float(r["L"]) for r in R["cpu"] if r["kind"] == kind and r["category"] == cat]
                right = [x for x in v if (x < 0 if cat == "lenis" else x > 0)]
                ref[f"{kind}|{cat}"] = dict(n=len(v), share_correct_sign=round(len(right) / len(v), 4) if v else None,
                                            median_L=round(float(np.median(v)), 3) if v else None)
        # 토큰 수 차와 L 의 관계(어휘·길이 편향 점검): 기준 자극에서
        tokref = {}
        for d_ in sorted({int(r["ntok_diff"]) for r in R["cpu"]}):
            v = [float(r["L"]) for r in R["cpu"] if int(r["ntok_diff"]) == d_ and r["kind"] == "original"]
            tokref[str(d_)] = dict(n=len(v), median_L=round(float(np.median(v)), 3) if v else None)
        t = {be: [r["seconds_per_stimulus"] for r in runs if r["model"] == m and r["split"] == "develop" and r["backend"] == be] for be in ("cpu", "mps")}
        sec = {be: (t[be][-1] if t[be] else None) for be in ("cpu", "mps")}
        proj = {be: (None if sec[be] is None else round(sec[be] * n_conf_stim / 3600, 2)) for be in ("cpu", "mps")}
        mx = max(dL) if dL else None
        allowed = bool(mx is not None and mx <= 1e-3 and proj["cpu"] is not None and proj["cpu"] > 6.0)
        ext = sorted(cpu, key=lambda r: -abs(float(r["L"])))[:5]
        # 방향 점검(β·w 아님): 항목마다 격자 모서리끼리 L 차의 부호. 조작이 L 을 격음 쪽으로 움직이면 양수
        tg = {r["stim_id"]: (int(r["target_vot_ms"]), float(r["target_f0_st"])) for r in man}
        byi = {}
        for r in cpu:
            byi.setdefault(r["item_id"], {})[tg[r["stim_id"]]] = float(r["L"])
        def share(hi, lo, byi=byi):
            d = [v[hi] - v[lo] for v in byi.values() if hi in v and lo in v]
            return dict(n=len(d), share_pos=round(sum(x > 0 for x in d) / len(d), 3) if d else None)
        direction = dict(both_corners=share((100, 6.5), (25, -6.5)), vot_only_f0zero=share((100, 0.0), (25, 0.0)),
                         f0_only_vot60=share((60, 6.5), (60, -6.5)))
        out["models"][m] = dict(n_cpu=len(S["cpu"]), n_mps=len(S["mps"]), n_common=len(common), abs_dL_cpu_mps=q(dL),
                                L_dist_cpu=q(Ls), ntok_diff_counts={str(k): tok.count(k) for k in sorted(set(tok))},
                                reference_sign=ref, reference_L_by_ntok_diff=tokref, direction_check=direction,
                                extremes=[dict(stim_id=r["stim_id"], L=round(float(r["L"]), 3)) for r in ext],
                                sec_per_stimulus=sec, projected_confirm_hours=proj, mps_allowed_for_confirm=allowed)
        json.dump(dict(command=out["command"], git_commit=out["git_commit"], model=m, rule="prereg/v2_amend_1.md §3: 최대 |ΔL| ≤ 1e-3 이고 CPU 예상 > 6 h",
                       max_abs_dL=mx, projected_cpu_hours=proj["cpu"], mps_allowed_for_confirm=allowed),
                  open(os.path.join(P3, f"backend_check_{m}.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(out, open(os.path.join(DEV, "pipeline_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for m, d in out["models"].items():
        print(m, "max|dL|", d["abs_dL_cpu_mps"].get("q100"), "q99", d["abs_dL_cpu_mps"].get("q99"), "proj h", d["projected_confirm_hours"],
              "mps_ok", d["mps_allowed_for_confirm"], "ref", {k: v["share_correct_sign"] for k, v in d["reference_sign"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pipeline", "precision"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"pipeline": cmd_pipeline, "precision": cmd_precision}[a.cmd](a)


if __name__ == "__main__":
    main()
