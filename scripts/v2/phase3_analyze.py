#!/usr/bin/env python3
"""V4 ⑩ (turn 117, confirm 채점 전에 커밋): RQ3 확증 분석 — prereg/v2_phase3.md §6·§7 + amend_1·amend_2·amend_3.

입력
  --split confirm : results/v2/phase3/scores_<model>.csv (split=confirm, CPU), ref_scores_<model>_confirm.csv
  --split develop : results/v2/phase3/develop/scores_<model>_cpu.csv (코드 시험용, 출력은 develop/analysis_dryrun/)
  예측변수는 stimuli_manifest.csv 의 측정값: VOT_n = measured_vot_ms/22.8, F0_n = measured_f0_st/1.846 (목표값 안 씀).
확증(§6·§7)
  주 모형 L ~ 1 + VOT_n + F0_n + (1 + VOT_n + F0_n | item), MixedLM REML lbfgs → 대체 ① (1|item) ② OLS + item 더미.
  내려가는 조건: «boundary» 없는 ConvergenceWarning · converged=False · 고정효과 공분산 비양정치. 사전학습 3모델 단계 맞추기.
  항목 부트스트랩 B=2,000, 시드 20261126(np.random.default_rng), 모든 모델에 같은 항목 표본. 실패는 빼고 세며,
  한 모델이라도 실패 > 10% 면 3모델을 다음 단계로(② 에서도 넘으면 그대로 CI·실패율 보고).
  CI = 95% 백분위. H3a: β_VOT CI 하한 > 0. H3b: β_F0 CI 하한 > 0.
  H3c: p = (#{w* ≤ 0.5} + 1)/(B_ok + 1), Holm 3군 α=0.05, 충족 = H3b 충족 ∧ Holm 기각.
  판정어: «사전 기준 충족(방향)» / «충족 안 됨». «VOT 우위»는 w_F0 CI 상한 < 0.5 일 때만.
기술(§6·§7): 모델 간 w_F0 차 CI(large-v3 − small, turbo − large-v3, 같은 부트스트랩 표본), 이상적 관찰자 0.862,
  포화 점검 (i) 가운데 격자(VOT 40~85 × F0 −3.25·0·+3.25, 목표 단계 기준) (ii) σ(L) 분수 응답 이항 GLM(logit, 항목 고정효과):
  주 판과 (i) 의 w_F0 차 > 0.1 이면 «격자 끝 포화 가능성» 문장. 범주 경계 곡선.
amend_3 기술 판: 경계(원판 + 항목 절편 뺀 판, 교차점 미정의 수), 항목 절편 분포·끝 뒤집힘, 줄임 이음매 공변량,
  VOT_n×F0_n 상호작용, 항목별 OLS 기울기와 |절편| 스피어먼, Zeroth-only(화자 군집 부트스트랩), 평음·격음 항목별.
자유 디코딩(§5 2차 지표)은 이 스크립트에서 하지 않는다(Whisper 생성 실행이 따로 필요).
출력: <out>/cue_weights.json, figures/v2/phase3_cue_weights.pdf·phase3_boundary.pdf·phase3_lspace.pdf (dry-run 은 <out>/fig_*.pdf)
usage: /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_analyze.py --split confirm
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P3 = os.path.join(ROOT, "results", "v2", "phase3")
MODELS = ["whisper-small", "whisper-large-v3", "whisper-large-v3-turbo"]
VOT_SD, F0_SD = 22.8, 1.846
SEED = 20261126
STAGES = ["mixed_slopes", "mixed_intercept", "ols_item_fe"]
W_IDEAL = 0.862
CENTRAL_VOT, CENTRAL_F0 = {40, 50, 60, 75, 85}, {-3.25, 0.0, 3.25}
VOT_GRID = [25, 40, 50, 60, 75, 85, 100]
F0_GRID = [-6.5, -3.25, 0.0, 3.25, 6.5]


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ 자료
def load(model, split):
    man = {r["stim_id"]: r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))}
    path = os.path.join(P3, f"scores_{model}.csv") if split == "confirm" else os.path.join(P3, "develop", f"scores_{model}_cpu.csv")
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["split"] != split:
            continue
        m = man[r["stim_id"]]
        assert m["excluded"] == "0" and m["split"] == split
        if split == "confirm":
            assert r["backend"] == "cpu", "confirm 은 CPU(D-V4-9)"
        seam = float(m["seam_spec_db_max"]) if (m["seam_spec_db_max"] not in ("", "None") and float(m["actual_delta_ms"]) < 0) else 0.0
        rows.append(dict(stim=r["stim_id"], item=r["item_id"], L=float(r["L"]), vot_n=float(m["measured_vot_ms"]) / VOT_SD,
                         f0_n=float(m["measured_f0_st"]) / F0_SD, tv=int(m["target_vot_ms"]), tf=float(m["target_f0_st"]),
                         cat=m["category"], stratum=m["stratum"], unit=m["unit"], seam_short=seam))
    return rows


# ------------------------------------------------------------------ 적합
def fit(rows, stage, extra=()):
    """→ dict(ok, beta{name}, why). 고정효과: 1, vot_n, f0_n, extra… 임의효과: stage 에 따라."""
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    items = sorted({r["item"] for r in rows})
    ix = {k: i for i, k in enumerate(items)}
    g = np.array([ix[r["item"]] for r in rows])
    L = np.array([r["L"] for r in rows])
    cols = ["vot_n", "f0_n"] + list(extra)
    Xc = np.column_stack([[(r["vot_n"] * r["f0_n"] if c == "vot_x_f0" else r[c]) for r in rows] for c in cols])
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            if stage == "ols_item_fe":
                G = np.zeros((len(g), len(items)))
                G[np.arange(len(g)), g] = 1.0
                res = sm.OLS(L, np.column_stack([Xc, G])).fit()
                b = res.params[:len(cols)]
                cov = res.cov_params()[:len(cols), :len(cols)]
                conv = True
            else:
                X = np.column_stack([np.ones(len(L)), Xc])
                exog_re = X[:, :3] if stage == "mixed_slopes" else X[:, :1]
                res = sm.MixedLM(L, X, groups=g, exog_re=exog_re).fit(reml=True, method="lbfgs")
                b = res.fe_params[1:1 + len(cols)]
                cov = res.cov_params()[:1 + len(cols), :1 + len(cols)]
                conv = bool(res.converged)
        bad = [str(w.message) for w in wl if issubclass(w.category, ConvergenceWarning) and "boundary" not in str(w.message).lower()]
        try:
            pd_ok = bool(np.all(np.linalg.eigvalsh(np.asarray(cov, dtype=float)) > 0))
        except Exception:  # noqa
            pd_ok = False
        if bad or not conv or not pd_ok:
            return dict(ok=False, why=";".join(sorted(set(m[:80] for m in bad))) + ("|notconv" if not conv else "") + ("|cov_not_pd" if not pd_ok else ""))
        return dict(ok=True, beta={c: float(v) for c, v in zip(cols, b, strict=True)})
    except Exception as e:  # noqa
        return dict(ok=False, why=f"exception:{type(e).__name__}:{str(e)[:60]}")


def wf0(beta):
    return abs(beta["f0_n"]) / (abs(beta["vot_n"]) + abs(beta["f0_n"]))


def resample(rows, units, draw, unit_key):
    """draw = 단위 색인 배열 → 복원추출 자료. 같은 단위가 여러 번 뽑히면 항목 ID 를 새로 붙여 다른 군집으로."""
    by = {}
    for r in rows:
        by.setdefault(r[unit_key], []).append(r)
    out = []
    for k, u in enumerate(draw):
        for r in by[units[u]]:
            out.append(dict(r, item=f"{k}:{r['item']}"))
    return out


def boot_task(args):
    rows, units, draws, unit_key, stage, extra = args
    return [fit(resample(rows, units, d, unit_key), stage, extra) for d in draws]


def bootstrap(pool, rows_by_model, stage, B, unit_key="item", extra=(), workers=8, seed=SEED):
    units = sorted({r[unit_key] for r in next(iter(rows_by_model.values()))})
    draws = np.random.default_rng(seed).integers(0, len(units), size=(B, len(units)))
    chunks = np.array_split(draws, workers)
    out = {}
    for m, rows in rows_by_model.items():
        assert sorted({r[unit_key] for r in rows}) == units, "모델마다 단위가 다르다"
        parts = pool.map(boot_task, [(rows, units, c, unit_key, stage, extra) for c in chunks])
        out[m] = [r for p in parts for r in p]
    return out, len(units)


def ci(v):
    v = np.asarray(v, dtype=float)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_boot(point, boots, B, extra=()):
    ok = [r for r in boots if r["ok"]]
    s = dict(boot_B=B, boot_ok=len(ok), boot_fail_rate=round(1 - len(ok) / B, 4))
    if not ok:
        return s
    for c in ["vot_n", "f0_n"] + list(extra):
        s[f"{c}_ci"] = ci([r["beta"][c] for r in ok])
    w = [wf0(r["beta"]) for r in ok]
    s["w_f0_ci"] = ci(w)
    s["p_onesided_w_gt_05"] = round((sum(x <= 0.5 for x in w) + 1) / (len(ok) + 1), 6)
    return s


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ 기술
def item_intercepts(rows):
    """항목 고정효과 OLS L ~ VOT_n + F0_n + item → 항목 절편(amend_3 §2-1 정의)."""
    import statsmodels.api as sm
    items = sorted({r["item"] for r in rows})
    ix = {k: i for i, k in enumerate(items)}
    G = np.zeros((len(rows), len(items)))
    G[np.arange(len(rows)), [ix[r["item"]] for r in rows]] = 1
    X = np.column_stack([[r["vot_n"] for r in rows], [r["f0_n"] for r in rows], G])
    res = sm.OLS(np.array([r["L"] for r in rows]), X).fit()
    return {it: float(res.params[2 + i]) for it, i in ix.items()}


def crossing(xs, ys):
    """VOT 축 L 곡선(목표 VOT 순)에서 처음 0 을 지나는 VOT(ms, 측정값 선형보간). 없으면 None."""
    for k in range(len(xs) - 1):
        a, b = ys[k], ys[k + 1]
        if a == 0:
            return xs[k]
        if a * b < 0:
            return xs[k] + (xs[k + 1] - xs[k]) * (-a) / (b - a)
    return None


def boundary(rows, icpt):
    out = {}
    for adj in (False, True):
        key = "minus_item_intercept" if adj else "raw"
        per_step, undefined, curves = {}, 0, {}
        for tf in F0_GRID:
            xs_all, n_def, n_tot, cvals = [], 0, 0, []
            for it in sorted({r["item"] for r in rows}):
                rr = sorted([r for r in rows if r["item"] == it and r["tf"] == tf], key=lambda r: r["tv"])
                if len(rr) < 2:
                    continue
                n_tot += 1
                ys = [r["L"] - (icpt[it] if adj else 0.0) for r in rr]
                c = crossing([r["vot_n"] * VOT_SD for r in rr], ys)
                if c is None:
                    undefined += 1
                else:
                    n_def += 1
                    cvals.append(c)
            for tv in VOT_GRID:
                v = [1 / (1 + np.exp(-(r["L"] - (icpt[r["item"]] if adj else 0.0)))) for r in rows if r["tf"] == tf and r["tv"] == tv]
                xs_all.append((tv, float(np.mean(v)) if v else None))
            curves[str(tf)] = xs_all
            mc = [(tv, p) for tv, p in xs_all if p is not None]
            pooled = crossing([tv for tv, _ in mc], [p - 0.5 for _, p in mc])
            per_step[str(tf)] = dict(n_item_curves=n_tot, n_defined=n_def, median_item_crossing_ms=None if not cvals else round(float(np.median(cvals)), 1),
                                     pooled_mean_sigma_crossing_ms=None if pooled is None else round(float(pooled), 1))
        out[key] = dict(per_f0_step=per_step, n_undefined_item_step=undefined, mean_sigma_curves=curves)
    return out


def flips(rows):
    out = {}
    for cat, corner in (("lenis", (100, 6.5)), ("aspirated", (25, -6.5))):
        its = sorted({r["item"] for r in rows if r["cat"] == cat})
        n = f = 0
        for it in its:
            c = [r["L"] for r in rows if r["item"] == it and (r["tv"], r["tf"]) == corner]
            if c:
                n += 1
                f += (c[0] > 0) == (cat == "lenis")
        out[cat] = dict(items=len(its), corner_available=n, flipped=f, share=None if not n else round(f / n, 4))
    return out


def item_slopes_corr(rows, icpt):
    from scipy.stats import spearmanr
    bv, bf, a = [], [], []
    for it in sorted(icpt):
        rr = [r for r in rows if r["item"] == it]
        X = np.column_stack([np.ones(len(rr)), [r["vot_n"] for r in rr], [r["f0_n"] for r in rr]])
        b = np.linalg.lstsq(X, np.array([r["L"] for r in rr]), rcond=None)[0]
        bv.append(b[1])
        bf.append(b[2])
        a.append(abs(icpt[it]))
    rv = spearmanr(bv, a)
    rf = spearmanr(bf, a)
    return dict(n_items=len(a), rho_bvot_absintercept=round(float(rv.statistic), 4), p_bvot=round(float(rv.pvalue), 6),
                rho_bf0_absintercept=round(float(rf.statistic), 4), p_bf0=round(float(rf.pvalue), 6))


def glm_fractional(rows):
    import statsmodels.api as sm
    items = sorted({r["item"] for r in rows})
    ix = {k: i for i, k in enumerate(items)}
    G = np.zeros((len(rows), len(items)))
    G[np.arange(len(rows)), [ix[r["item"]] for r in rows]] = 1
    X = np.column_stack([[r["vot_n"] for r in rows], [r["f0_n"] for r in rows], G])
    y = np.array([1 / (1 + np.exp(-r["L"])) for r in rows])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        b = dict(vot_n=float(res.params[0]), f0_n=float(res.params[1]))
        return dict(ok=True, beta=b, w_f0=round(wf0(b), 4), share_p_below_001_or_above_099=round(float(np.mean((y < 0.01) | (y > 0.99))), 4))
    except Exception as e:  # noqa
        return dict(ok=False, why=str(e)[:80])


# ------------------------------------------------------------------ 그림
def figures(res, outdir, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    ms = res["models"]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for k, m in enumerate(ms):
        lo, hi = m["w_f0_ci"]
        axs[0].errorbar([k], [m["w_f0"]], yerr=[[m["w_f0"] - lo], [hi - m["w_f0"]]], fmt="o", color="black", capsize=3)
    axs[0].axhline(0.5, color="tab:red", lw=0.8, ls="--", label="0.5 (H3c)")
    axs[0].axhline(W_IDEAL, color="tab:blue", lw=0.8, ls=":", label="ideal observer 0.862")
    axs[0].set_xticks(range(len(ms)))
    axs[0].set_xticklabels([m["name"].replace("whisper-", "") for m in ms])
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("w_F0 = |b_F0| / (|b_VOT| + |b_F0|)")
    axs[0].legend(frameon=False, loc="lower right")
    for k, m in enumerate(ms):
        for j, (key, cik, col) in enumerate((("vot_coef", "vot_ci", "tab:orange"), ("f0_coef", "f0_ci", "tab:green"))):
            lo, hi = m[cik]
            axs[1].errorbar([k + (j - 0.5) * 0.25], [m[key]], yerr=[[m[key] - lo], [hi - m[key]]], fmt="o", color=col, capsize=3,
                            label=("VOT" if key == "vot_coef" else "F0") if k == 0 else None)
    axs[1].axhline(0, color="grey", lw=0.6)
    axs[1].set_xticks(range(len(ms)))
    axs[1].set_xticklabels([m["name"].replace("whisper-", "") for m in ms])
    axs[1].set_ylabel("log-odds per natural within-category SD")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}cue_weights.pdf"))
    plt.close(fig)
    fig, axs = plt.subplots(2, len(ms), figsize=(3.2 * len(ms), 5.6), squeeze=False)
    cmap = plt.get_cmap("coolwarm")
    for k, m in enumerate(ms):
        for row, key in enumerate(("raw", "minus_item_intercept")):
            ax = axs[row][k]
            cur = m["descriptive"]["boundary"][key]["mean_sigma_curves"]
            for j, tf in enumerate(F0_GRID):
                pts = [(tv, p) for tv, p in cur[str(tf)] if p is not None]
                ax.plot([a for a, _ in pts], [b for _, b in pts], marker="o", ms=2.5, color=cmap(j / 4), label=f"F0 {tf:+.2f} st")
            ax.axhline(0.5, color="grey", lw=0.6, ls="--")
            ax.set_ylim(0, 1)
            ax.set_xlabel("target VOT (ms)")
            ax.set_ylabel("mean P(aspirated) = mean σ(L" + (")" if key == "raw" else " − item intercept)"))
            ax.set_title(m["name"].replace("whisper-", "") + (" — raw" if key == "raw" else " — item intercept removed"), fontsize=8)
            if k == 0 and row == 0:
                ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}boundary.pdf"))
    plt.close(fig)
    fig, axs = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3), squeeze=False)
    for k, m in enumerate(ms):
        Z = np.array(m["descriptive"]["lspace_mean_L_minus_intercept"])
        ax = axs[0][k]
        cs = ax.contourf(VOT_GRID, F0_GRID, Z, levels=12, cmap="coolwarm")
        ax.contour(VOT_GRID, F0_GRID, Z, levels=[0], colors="black", linewidths=0.8)
        fig.colorbar(cs, ax=ax, fraction=0.046)
        ax.set_xlabel("target VOT (ms)")
        ax.set_ylabel("target F0 shift (st)")
        ax.set_title(m["name"].replace("whisper-", "") + ": mean (L − item intercept)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{prefix}lspace.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ 본체
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["confirm", "develop"])
    ap.add_argument("--B", type=int, default=2000, help="사전등록 2000. develop 코드 시험에만 줄인다")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.split == "confirm" and a.B != 2000:
        sys.exit("confirm 은 B=2000(§6)")
    outdir = os.path.join(P3, "develop", "analysis_dryrun") if a.split == "develop" else P3
    figdir = outdir if a.split == "develop" else os.path.join(ROOT, "figures", "v2")
    prefix = "fig_phase3_" if a.split == "develop" else "phase3_"
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    t0 = time.time()
    rows = {m: load(m, a.split) for m in MODELS}
    items = sorted({r["item"] for r in rows[MODELS[0]]})
    for m in MODELS:
        assert sorted({r["item"] for r in rows[m]}) == items
    log = {}
    # 1) 점추정 단계 맞추기
    point, si = {}, None
    for k, st in enumerate(STAGES):
        point[st] = {m: fit(rows[m], st) for m in MODELS}
        log[f"point_{st}"] = {m: (r.get("why") or "ok") for m, r in point[st].items()}
        if all(r["ok"] for r in point[st].values()):
            si = k
            break
    if si is None:
        sys.exit("세 단계 모두 점추정 실패")
    with Pool(a.workers) as pool:
        # 2) 부트스트랩 + 10% 규칙
        while True:
            st = STAGES[si]
            if st not in point:
                point[st] = {m: fit(rows[m], st) for m in MODELS}
                log[f"point_{st}"] = {m: (r.get("why") or "ok") for m, r in point[st].items()}
            if not all(r["ok"] for r in point[st].values()) and si < len(STAGES) - 1:
                si += 1   # 부트스트랩 때문에 내려온 단계에서 점추정이 실패하면 한 단계 더(사전등록에 없는 경우 — 기록에 남는다)
                continue
            boots, n_units = bootstrap(pool, rows, st, a.B, workers=a.workers)
            fr = {m: sum(not r["ok"] for r in boots[m]) / a.B for m in MODELS}
            log[f"boot_fail_{st}"] = fr
            if max(fr.values()) > 0.10 and si < len(STAGES) - 1:
                si += 1
                continue
            break
        stage = STAGES[si]
        # 3) 확증 요약
        ms = []
        for m in MODELS:
            pt = point[stage][m]
            s = summarize_boot(pt, boots[m], a.B)
            ms.append(dict(name=m, stage=stage, n=len(items), n_items=len(items), n_stimuli=len(rows[m]),
                           vot_coef=round(pt["beta"]["vot_n"], 4), f0_coef=round(pt["beta"]["f0_n"], 4),
                           vot_ci=s["vot_n_ci"], f0_ci=s["f0_n_ci"], w_f0=round(wf0(pt["beta"]), 4), w_f0_ci=s["w_f0_ci"],
                           p_onesided=s["p_onesided_w_gt_05"], boot_B=a.B, boot_ok=s["boot_ok"], boot_fail_rate=s["boot_fail_rate"]))
        adj = holm([x["p_onesided"] for x in ms])
        for x, h in zip(ms, adj, strict=True):
            x["holm_p"] = round(h, 6)
            x["H3a"] = "사전 기준 충족(방향)" if x["vot_ci"][0] > 0 else "충족 안 됨"
            x["H3b"] = "사전 기준 충족(방향)" if x["f0_ci"][0] > 0 else "충족 안 됨"
            x["H3c_holm_reject"] = bool(h < 0.05)
            x["H3c"] = "사전 기준 충족(방향)" if (x["H3b"].startswith("사전") and h < 0.05) else "충족 안 됨"
            x["vot_dominance_statement_allowed"] = bool(x["w_f0_ci"][1] < 0.5)
            x["holm"] = dict(p_adj=x["holm_p"], reject=x["H3c_holm_reject"], alpha=0.05, family="사전학습 3모델")
        # 모델 간 차(같은 부트스트랩 표본, 둘 다 성공한 반복)
        def diff(a_, b_):
            d = [wf0(x["beta"]) - wf0(y["beta"]) for x, y in zip(boots[a_], boots[b_], strict=True) if x["ok"] and y["ok"]]
            return dict(point=round(wf0(point[stage][a_]["beta"]) - wf0(point[stage][b_]["beta"]), 4), ci=ci(d), n_boot=len(d))
        between = {"large-v3 − small": diff("whisper-large-v3", "whisper-small"),
                   "turbo − large-v3": diff("whisper-large-v3-turbo", "whisper-large-v3")}
        # 4) 기술 판
        def sub_boot(name, sel=None, extra=(), unit_key="item"):
            rr = {m: [r for r in rows[m] if (sel is None or sel(r))] for m in MODELS}
            pts = {m: fit(rr[m], stage, extra) for m in MODELS}
            bb, nu = bootstrap(pool, rr, stage, a.B, unit_key=unit_key, extra=extra, workers=a.workers)
            o = {}
            for m in MODELS:
                s_ = summarize_boot(pts[m], bb[m], a.B, extra)
                o[m] = dict(point_ok=pts[m]["ok"], why=pts[m].get("why"), n_items=len({r["item"] for r in rr[m]}), n_units=nu,
                            n_stimuli=len(rr[m]), beta=None if not pts[m]["ok"] else {k: round(v, 4) for k, v in pts[m]["beta"].items()},
                            w_f0=None if not pts[m]["ok"] else round(wf0(pts[m]["beta"]), 4), **s_)
            return o
        desc = {}
        desc["interaction_vot_x_f0"] = sub_boot("interaction", extra=("vot_x_f0",))
        desc["seam_short_covariate"] = sub_boot("seam", extra=("seam_short",))
        desc["zeroth_only_speaker_cluster"] = sub_boot("zeroth", sel=lambda r: r["stratum"].startswith("zeroth"), unit_key="unit")
        desc["lenis_items_only"] = sub_boot("lenis", sel=lambda r: r["cat"] == "lenis")
        desc["aspirated_items_only"] = sub_boot("asp", sel=lambda r: r["cat"] == "aspirated")
    for m_ in ms:
        m = m_["name"]
        icpt = item_intercepts(rows[m])
        cats = {r["item"]: r["cat"] for r in rows[m]}
        strata = {r["item"]: r["stratum"] for r in rows[m]}
        central = [r for r in rows[m] if r["tv"] in CENTRAL_VOT and r["tf"] in CENTRAL_F0]
        sat_i = fit(central, stage)
        sat_ii = glm_fractional(rows[m])
        w_i = None if not sat_i["ok"] else round(wf0(sat_i["beta"]), 4)
        Z = [[float(np.mean([r["L"] - icpt[r["item"]] for r in rows[m] if r["tv"] == tv and r["tf"] == tf] or [np.nan])) for tv in VOT_GRID] for tf in F0_GRID]
        m_["saturation"] = dict(
            central_grid=dict(ok=sat_i["ok"], n_stimuli=len(central), w_f0=w_i,
                              beta=None if not sat_i["ok"] else {k: round(v, 4) for k, v in sat_i["beta"].items()},
                              diff_from_main=None if w_i is None else round(w_i - m_["w_f0"], 4),
                              flag_statement=bool(w_i is not None and abs(w_i - m_["w_f0"]) > 0.1)),
            fractional_glm=sat_ii)
        m_["ideal_observer_w_f0"] = W_IDEAL
        m_["descriptive"] = dict(
            item_intercept=dict(by_category={c: dict(n=sum(1 for i in icpt if cats[i] == c),
                                                     q=[round(float(x), 3) for x in np.percentile([icpt[i] for i in icpt if cats[i] == c], [5, 25, 50, 75, 95])])
                                             for c in ("lenis", "aspirated")}),
            corner_flips=flips(rows[m]), boundary=boundary(rows[m], icpt), item_slopes_vs_abs_intercept=item_slopes_corr(rows[m], icpt),
            lspace_mean_L_minus_intercept=Z,
            n_items_by_stratum_category={f"{s}|{c}": sum(1 for i in icpt if strata[i] == s and cats[i] == c)
                                         for s in ("zeroth_dev", "zeroth_train", "fleurs_dev") for c in ("lenis", "aspirated")},
            subsets={k: v[m] for k, v in desc.items()})
    res = dict(command=" ".join([".venv/bin/python", "scripts/v2/phase3_analyze.py"] + sys.argv[1:]), git_commit=git_head(),
               split=a.split, prereg=["prereg/v2_phase3.md", "prereg/v2_amend_1.md", "prereg/v2_amend_2.md", "prereg/v2_amend_3.md"],
               scale=dict(vot_ms_per_unit=VOT_SD, f0_st_per_unit=F0_SD), seed=SEED, stage=stage, stage_log=log,
               holm_family=MODELS, between_model_w_f0=between, models=ms, seconds=round(time.time() - t0, 1),
               free_decoding="실행 안 함(§5 2차 지표, 이 스크립트 범위 밖)")
    json.dump(res, open(os.path.join(outdir, "cue_weights.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    figures(res, figdir, prefix)
    print("done", a.split, "stage", stage, "B", a.B, "seconds", res["seconds"], "→", os.path.relpath(os.path.join(outdir, "cue_weights.json"), ROOT))


if __name__ == "__main__":
    main()
