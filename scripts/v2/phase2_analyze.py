#!/usr/bin/env python3
"""V2 분석 (turn 106). 입력 results/v2/phase2/tokens.csv (phase2_measure.py). 규칙 = reports/phase2_plan.md §10 (2388c8a).

출력: agreement.json · replication.json · summary.json · figures/v2/phase2_*.pdf
불확실성: 화자 군집 부트스트랩 B=10,000 (seed 0), 95% 백분위 구간.
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_analyze.py
"""
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "v2", "phase2")
FIG = os.path.join(ROOT, "figures", "v2")
B = 10000
CATS = ("lenis", "aspirated", "fortis")
POS = ("initial_after_pause", "initial_no_pause", "medial")
RULE = "§10.4 규칙 1~5(align_fail·spn·map_fail, no_burst·no_voicing, jitter_unstable, burst_at_edge, short_stop)를 적용한 뒤 AutoVOT 15 ms 와 A v2 가 둘 다 값이 있는 토큰. 두 값 차이로는 빼지 않는다."


def f(v):
    try:
        return None if v in ("", "None", None) else float(v)
    except ValueError:
        return None


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "tokens.csv"), encoding="utf-8")))
    for r in rows:
        for k in ("vot_landmark_ms", "vot_autovot_ms", "vot_autovot5_ms", "f0_onset_st_z", "f0_onset_w2_st_z", "f0_mid_st_z",
                  "closure_voicing", "mfa_stop_ms", "onset_a", "mfa_vowel_start", "autovot15_run_range"):
            r[k] = f(r[k])
        r["autovot_floor"] = int(r["autovot_floor"])
        r["octave_fixed"] = int(r["octave_fixed"])
        r["jit_av15"] = json.loads(r["jit_av15"])
    return rows


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ 통계 도구
def auc(neg, pos):
    """P(pos > neg) + 0.5 P(=). numpy 순위."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if len(neg) == 0 or len(pos) == 0:
        return None
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # 동점 평균 순위
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cluster_boot(groups, stat, seed=0, b=B):
    """groups: {speaker: payload}. stat(list of payloads) → float 또는 None."""
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    pt = stat([groups[k] for k in keys])
    vals = []
    for _ in range(b):
        s = rng.integers(0, len(keys), len(keys))
        v = stat([groups[keys[i]] for i in s])
        if v is not None and np.isfinite(v):
            vals.append(v)
    if pt is None or not vals:
        return dict(est=pt, lo=None, hi=None, n_boot=len(vals))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(est=round(float(pt), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n_boot=len(vals))


def by_spk(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["speaker"]].append(r)
    return g


def ovl(a, b):
    """두 표본의 커널 밀도 겹친 넓이."""
    from scipy.stats import gaussian_kde
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or len(b) < 5:
        return None
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    xs = np.linspace(lo - 10, hi + 10, 800)
    pa, pb = gaussian_kde(a)(xs), gaussian_kde(b)(xs)
    return float(np.trapezoid(np.minimum(pa, pb), xs))


# ------------------------------------------------------------------ 일치도
def agreement(rows):
    kept = [r for r in rows if r["exclude_reason"] == "" and r["vot_autovot_ms"] is not None and r["vot_landmark_ms"] is not None]

    def block(rr):
        if len(rr) < 3:
            return dict(n=len(rr))
        a = np.array([r["vot_autovot_ms"] for r in rr])
        b = np.array([r["vot_landmark_ms"] for r in rr])
        d = a - b
        g = by_spk(rr)

        def mae(ps):
            x = [abs(r["vot_autovot_ms"] - r["vot_landmark_ms"]) for p in ps for r in p]
            return float(np.mean(x)) if x else None

        def md(ps):
            x = [r["vot_autovot_ms"] - r["vot_landmark_ms"] for p in ps for r in p]
            return float(np.mean(x)) if x else None

        def pr(ps):
            x = [(r["vot_autovot_ms"], r["vot_landmark_ms"]) for p in ps for r in p]
            if len(x) < 3:
                return None
            x = np.array(x)
            return float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) if x[:, 0].std() > 0 and x[:, 1].std() > 0 else None
        sd = float(d.std(ddof=1))
        return dict(n=len(rr), n_speakers=len(g), mae_ms=round(float(np.abs(d).mean()), 2),
                    mean_diff_av_minus_a_ms=round(float(d.mean()), 2),
                    bland_altman=dict(bias_ms=round(float(d.mean()), 2), loa_lo_ms=round(float(d.mean() - 1.96 * sd), 2),
                                      loa_hi_ms=round(float(d.mean() + 1.96 * sd), 2)),
                    pearson_r=round(float(np.corrcoef(a, b)[0, 1]), 4),
                    share_absdiff_gt25ms=round(float((np.abs(d) > 25).mean()), 4),
                    ci_speaker_boot=dict(mae_ms=cluster_boot(g, mae, b=2000), mean_diff_ms=cluster_boot(g, md, b=2000),
                                         pearson_r=cluster_boot(g, pr, b=2000)))
    res = dict(n=len(kept), excluded_rule=RULE, autovot_setting="AutoVOT 0.94.1 기본 모델, --min_vot_length 15",
               landmark="A v2 (phase2_lib.landmark_a version=2, 03a29df 동결)")
    allb = block(kept)
    res.update(mae_ms=allb["mae_ms"], pearson_r=allb["pearson_r"], mean_diff_av_minus_a_ms=allb["mean_diff_av_minus_a_ms"],
               bland_altman=allb["bland_altman"], ci_speaker_boot=allb["ci_speaker_boot"], n_speakers=allb["n_speakers"])
    res["by_category"] = {c: block([r for r in kept if r["category"] == c]) for c in CATS}
    res["by_position"] = {p: block([r for r in kept if r["position"] == p]) for p in POS}
    res["by_category_x_position"] = {f"{c}|{p}": block([r for r in kept if r["category"] == c and r["position"] == p]) for c in CATS for p in POS}
    res["without_autovot_floor"] = block([r for r in kept if not r["autovot_floor"]])
    res["autovot5_vs_a"] = {c: (lambda rr: dict(n=len(rr), mae_ms=round(float(np.mean([abs(r["vot_autovot5_ms"] - r["vot_landmark_ms"]) for r in rr])), 2) if rr else None,
                                                mean_diff_ms=round(float(np.mean([r["vot_autovot5_ms"] - r["vot_landmark_ms"] for r in rr])), 2) if rr else None))(
        [r for r in kept if r["vot_autovot5_ms"] is not None and (c == "all" or r["category"] == c)]) for c in ("all",) + CATS}
    # 차이가 VOT 크기에 따라 달라지나(봉인 격자: A 가 긴 VOT 를 짧게 잼 → AV−A 가 VOT 클수록 +)
    m = np.array([(r["vot_autovot_ms"] + r["vot_landmark_ms"]) / 2 for r in kept])
    d = np.array([r["vot_autovot_ms"] - r["vot_landmark_ms"] for r in kept])
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 200)]
    res["diff_by_mean_vot"] = {f"{a}-{b}": dict(n=int(((m >= a) & (m < b)).sum()),
                                                mean_diff_av_minus_a_ms=round(float(d[(m >= a) & (m < b)].mean()), 2) if ((m >= a) & (m < b)).any() else None)
                               for a, b in bins}
    res["diff_vs_mean_slope"] = round(float(np.polyfit(m, d, 1)[0]), 4) if len(m) > 2 else None
    # 흔들기: AutoVOT 15 ms (A 는 제외 규칙 3 에 이미 들어감)
    jit = []
    base = [r for r in rows if r["vot_autovot_ms"] is not None and r["exclude_reason"] in ("", "jitter_unstable", "burst_at_edge", "short_stop")]
    for j, (p, q) in enumerate([(-20, -20), (20, 20), (-20, 20), (20, -20)]):
        dd = [r["jit_av15"][j] - r["vot_autovot_ms"] for r in base if r["jit_av15"][j] is not None]
        jit.append(dict(shift_start_ms=p, shift_end_ms=q, n=len(dd), median_abs_change_ms=round(float(np.median(np.abs(dd))), 2),
                        share_change_gt5ms=round(float(np.mean(np.abs(np.array(dd)) > 5)), 4),
                        n_lost=sum(1 for r in base if r["jit_av15"][j] is None)))
    res["jitter_pm20ms_autovot15"] = jit
    rr_ = [r["autovot15_run_range"] for r in rows if r["autovot15_run_range"] is not None]
    res["autovot15_rerun_instability"] = dict(n=len(rr_), share_range_gt5ms=round(float(np.mean(np.array(rr_) > 5)), 4) if rr_ else None,
                                             share_range_gt0=round(float(np.mean(np.array(rr_) > 0)), 4) if rr_ else None,
                                             note="같은 입력·같은 설정으로 3회 실행한 값의 범위(§10.7). vot_autovot_ms 는 3회 중앙값")
    ja = Counter(r["exclude_reason"] for r in rows)
    res["jitter_a_unstable_tokens"] = ja.get("jitter_unstable", 0)
    res["n_categories_ge100"] = {c: res["by_category"][c]["n"] >= 100 for c in CATS}
    return res, kept


# ------------------------------------------------------------------ 재현
def replication(rows):
    base = [r for r in rows if r["category"] in CATS]

    def vot_key(r, m):
        return r["vot_landmark_ms"] if m == "A" else r["vot_autovot_ms"]

    def sel(rr, m, variant):
        out = []
        for r in rr:
            if variant == "main":
                if r["exclude_reason"] != "":
                    continue
                v = vot_key(r, m)
            elif variant == "fill_autovot":     # (a) A 제외 토큰을 AutoVOT 15 로 채움 (구조적 제외 align/spn/map 은 유지)
                if r["exclude_reason"] in ("align_fail", "spn", "map_fail"):
                    continue
                v = r["vot_landmark_ms"] if r["exclude_reason"] == "" else r["vot_autovot_ms"]
            elif variant == "autovot_noexcl":   # (b) 제외 2~5 없이 AutoVOT 15 만
                if r["exclude_reason"] in ("align_fail", "spn", "map_fail"):
                    continue
                v = r["vot_autovot_ms"]
            if v is not None:
                out.append(dict(r, _v=v))
        return out

    def med_diff(c1, c2):
        def st(ps):
            a = [r["_v"] for p in ps for r in p if r["category"] == c1]
            b = [r["_v"] for p in ps for r in p if r["category"] == c2]
            return float(np.median(a) - np.median(b)) if a and b else None
        return st

    def e1(rr):
        g = by_spk(rr)
        d1 = cluster_boot(g, med_diff("fortis", "lenis"))
        d2 = cluster_boot(g, med_diff("fortis", "aspirated"))
        ok = [x["hi"] is not None and x["hi"] < 0 for x in (d1, d2)]
        return dict(n={c: sum(r["category"] == c for r in rr) for c in CATS},
                    median_ms={c: (round(float(np.median([r["_v"] for r in rr if r["category"] == c])), 1) if any(r["category"] == c for r in rr) else None) for c in CATS},
                    fortis_minus_lenis=d1, fortis_minus_aspirated=d2,
                    verdict="재현" if all(ok) else ("부분" if any(ok) else "불재현"))

    def e2(rr):
        rr = [r for r in rr if r["category"] in ("lenis", "aspirated") and r["f0_onset_st_z"] is not None]
        g = by_spk(rr)

        def a_vot(ps):
            x = [r for p in ps for r in p]
            return auc([r["_v"] for r in x if r["category"] == "lenis"], [r["_v"] for r in x if r["category"] == "aspirated"])

        def a_f0(ps):
            x = [r for p in ps for r in p]
            return auc([r["f0_onset_st_z"] for r in x if r["category"] == "lenis"], [r["f0_onset_st_z"] for r in x if r["category"] == "aspirated"])

        def dif(ps):
            u, v = a_f0(ps), a_vot(ps)
            return None if u is None or v is None else u - v
        av, af, dd = cluster_boot(g, a_vot), cluster_boot(g, a_f0), cluster_boot(g, dif)
        c1 = dd["lo"] is not None and dd["lo"] > 0
        c2 = av["est"] is not None and av["est"] <= 0.80
        lv = [r["_v"] for r in rr if r["category"] == "lenis"]
        asv = [r["_v"] for r in rr if r["category"] == "aspirated"]
        return dict(n=dict(lenis=len(lv), aspirated=len(asv)), n_speakers=len(g), auc_vot=av, auc_f0_w1=af, auc_f0_minus_vot=dd,
                    ovl_vot=round(ovl(lv, asv), 4) if ovl(lv, asv) is not None else None,
                    median_vot_ms=dict(lenis=round(float(np.median(lv)), 1) if lv else None, aspirated=round(float(np.median(asv)), 1) if asv else None),
                    verdict="재현" if (c1 and c2) else ("부분" if (c1 or c2) else "불재현"))

    def e3(rr, key="f0_onset_st_z"):
        rr = [r for r in rr if r[key] is not None]
        g = by_spk(rr)

        def md(c1, c2):
            def st(ps):
                a = [r[key] for p in ps for r in p if r["category"] == c1]
                b = [r[key] for p in ps for r in p if r["category"] == c2]
                return float(np.median(a) - np.median(b)) if a and b else None
            return st
        al, fl = cluster_boot(g, md("aspirated", "lenis")), cluster_boot(g, md("fortis", "lenis"))
        if al["lo"] is not None and al["lo"] > 0:
            v = "재현" if al["est"] >= 0.5 else "부분"
        else:
            v = "불재현"
        return dict(n={c: sum(r["category"] == c for r in rr) for c in CATS}, aspirated_minus_lenis_z=al, fortis_minus_lenis_z=fl, verdict=v)

    out = dict(unit="initial_after_pause", bootstrap=f"화자 군집 B={B}, 95% 백분위", rules_commit="2388c8a")
    ap = [r for r in base if r["position"] == "initial_after_pause"]
    ini = [r for r in base if r["position"] in ("initial_after_pause", "initial_no_pause")]
    for m in ("A", "AV15"):
        for var in ("main", "fill_autovot", "autovot_noexcl"):
            if m == "AV15" and var != "main":
                continue
            key = f"{m}|{var}"
            s_ap = sel(ap, m, var)
            out[key] = dict(E1=e1(s_ap), E2=e2(s_ap))
            if out[key]["E1"]["n"]["fortis"] < 30:
                out[key]["E1_initial_all"] = e1(sel(ini, m, var))
    s = sel(ap, "A", "main")
    out["E3_w1"] = e3(s, "f0_onset_st_z")
    out["E3_w2_sensitivity"] = e3(s, "f0_onset_w2_st_z")
    out["E3_w1_no_octave_fixed"] = e3([r for r in s if not r["octave_fixed"]], "f0_onset_st_z")
    # E4 폐쇄 구간 유성
    med = [r for r in base if r["category"] == "lenis" and r["position"] == "medial" and r["voiced_context"] == "voiced"
           and r["closure_voicing"] is not None and r["exclude_reason"] in ("", "no_burst")]
    apl = [r for r in base if r["category"] == "lenis" and r["position"] == "initial_after_pause" and r["closure_voicing"] is not None
           and r["exclude_reason"] in ("", "no_burst")]
    g = by_spk(med + apl)

    def e4s(ps):
        a = [r["closure_voicing"] for p in ps for r in p if r["position"] == "medial"]
        b = [r["closure_voicing"] for p in ps for r in p if r["position"] == "initial_after_pause"]
        return float(np.median(a) - np.median(b)) if a and b else None
    d4 = cluster_boot(g, e4s)
    out["E4"] = dict(n=dict(medial_voiced_context=len(med), after_pause=len(apl)),
                     median=dict(medial_voiced_context=round(float(np.median([r["closure_voicing"] for r in med])), 3) if med else None,
                                 after_pause=round(float(np.median([r["closure_voicing"] for r in apl])), 3) if apl else None),
                     diff=d4, verdict="재현" if (d4["lo"] is not None and d4["lo"] > 0) else "불재현",
                     note="no_burst 토큰은 VOT 는 없지만 폐쇄 구간 유성 비율은 잴 수 있어 넣었다(파열 대신 구간 끝 −10 ms).")
    # 측정기 일치 조건
    fin = {}
    for e in ("E1", "E2"):
        va, vb = out["A|main"][e]["verdict"], out["AV15|main"][e]["verdict"]
        fin[e] = va if va == vb else f"측정기 의존 (A {va} · AutoVOT {vb})"
        ea, eb = out["A|fill_autovot"][e]["verdict"], out["A|autovot_noexcl"][e]["verdict"]
        fin[e + "_depends_on_exclusion"] = not (va == ea == eb)
    fin["E3"] = out["E3_w1"]["verdict"]
    fin["E4"] = out["E4"]["verdict"]
    out["final"] = fin
    # 성별 (기술)
    sexd = {}
    for sx in ("f", "m"):
        ss = [r for r in s if r["sex"] == sx]
        sexd[sx] = dict(n_speakers=len({r["speaker"] for r in ss}), E2=e2(ss), E3=e3(ss))
    out["by_sex"] = sexd
    return out


# ------------------------------------------------------------------ 분류기·오류 토큰
def classifier(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data = [r for r in rows if r["exclude_reason"] == "" and r["category"] in CATS and r["f0_onset_st_z"] is not None]
    res = {}
    for grp, pred in (("initial_after_pause", lambda r: r["position"] == "initial_after_pause"),
                      ("other", lambda r: r["position"] != "initial_after_pause")):
        dd = [r for r in data if pred(r)]
        if len(dd) < 30 or len({r["speaker"] for r in dd}) < 5:
            res[grp] = dict(n=len(dd), note="표본이 작아 건너뜀")
            continue
        X = np.array([[r["vot_landmark_ms"], r["f0_onset_st_z"]] for r in dd])
        y = np.array([CATS.index(r["category"]) for r in dd])
        spk = sorted({r["speaker"] for r in dd})
        gid = np.array([spk.index(r["speaker"]) for r in dd])
        post = np.zeros((len(dd), 3))
        for tr, te in GroupKFold(n_splits=5).split(X, y, gid):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            m.fit(X[tr], y[tr])
            p = np.zeros((len(te), 3))
            p[:, m.classes_] = m.predict_proba(X[te])
            post[te] = p
        pr = post.argmax(1)
        for r, p, q in zip(dd, post, pr):
            r["_amb"] = float(p[CATS.index(r["category"])])
            r["_pred"] = CATS[q]
            r["_pfortis"] = float(p[2])
        cm = [[int(((y == a) & (pr == b)).sum()) for b in range(3)] for a in range(3)]
        rec = {c: round(float((pr[y == k] == k).mean()), 4) if (y == k).any() else None for k, c in enumerate(CATS)}
        # 다수 범주 기준선
        maj = Counter(y).most_common(1)[0]
        res[grp] = dict(n=len(dd), n_speakers=len(spk), accuracy=round(float((pr == y).mean()), 4),
                        majority_baseline=round(maj[1] / len(y), 4), recall=rec, confusion_rows_true_cols_pred=cm,
                        balanced_accuracy=round(float(np.mean([v for v in rec.values() if v is not None])), 4))
    res["setting"] = "다항 로지스틱(scikit-learn, 표준화, L2 C=1), 입력 VOT(A v2)·F0 W1 z, 화자 묶음 GroupKFold 5, 위치별"
    # 오류 토큰 (Q4·복원율)
    ev = [r for r in data if "_amb" in r and r["whisper_correct"] in ("0", "1")]
    q4 = {}
    for name, sub in (("all", ev), ("dev", [r for r in ev if r["split"] == "dev"]), ("train", [r for r in ev if r["split"] == "train"])):
        err = [r for r in sub if r["whisper_correct"] == "0"]
        ok = [r for r in sub if r["whisper_correct"] == "1"]
        d = dict(n_error=len(err), n_correct=len(ok), n_error_speakers=len({r["speaker"] for r in err}))
        if err and ok:
            a_ = auc([r["_amb"] for r in err], [r["_amb"] for r in ok])  # 정답 토큰 사후확률이 더 높을 확률
            d["auc_correct_more_certain"] = round(a_, 4)
            d["recovery_rate"] = round(float(np.mean([r["_pred"] == r["category"] for r in err])), 4)
            d["median_amb"] = dict(error=round(float(np.median([r["_amb"] for r in err])), 4), correct=round(float(np.median([r["_amb"] for r in ok])), 4))
            # 화자 층화 순열
            rng = np.random.default_rng(0)
            g = defaultdict(list)
            for r in sub:
                g[r["speaker"]].append((r["_amb"], r["whisper_correct"] == "0"))
            amb = np.array([x for k in sorted(g) for x, _ in g[k]])
            lab = [np.array([e for _, e in g[k]]) for k in sorted(g)]
            cnt = 0
            nperm = 10000
            for _ in range(nperm):
                pl = np.concatenate([rng.permutation(v) for v in lab])
                if pl.sum() == 0 or (~pl).sum() == 0:
                    continue
                if auc(amb[pl], amb[~pl]) >= a_:
                    cnt += 1
            d["perm_p_one_sided"] = round((cnt + 1) / (nperm + 1), 5)
            d["acoustic_label"] = dict(n=sum(r["v1_surface_class"] == "acoustic" for r in err),
                                       median_amb=round(float(np.median([r["_amb"] for r in err if r["v1_surface_class"] == "acoustic"])), 4)
                                       if any(r["v1_surface_class"] == "acoustic" for r in err) else None,
                                       share_below_correct_q25=round(float(np.mean([r["_amb"] < np.percentile([o["_amb"] for o in ok], 25)
                                                                                    for r in err if r["v1_surface_class"] == "acoustic"])), 4)
                                       if any(r["v1_surface_class"] == "acoustic" for r in err) else None)
        q4[name] = d
    return res, q4, data


def v1_handover(rows):
    # (b) 어절 첫 철자 평음: g2pk2 경음화 예측 × 휴지
    b = {}
    for pos in ("initial_after_pause", "initial_no_pause"):
        for cat in ("lenis", "fortis"):
            rr = [r for r in rows if r["series"] == "lenis" and r["category"] == cat and r["position"] == pos and r["exclude_reason"] == ""]
            b[f"{pos}|g2pk2_{cat}"] = dict(n=len(rr),
                                           median_vot_a=round(float(np.median([r["vot_landmark_ms"] for r in rr])), 1) if rr else None,
                                           median_vot_av15=round(float(np.median([r["vot_autovot_ms"] for r in rr if r["vot_autovot_ms"] is not None])), 1) if rr else None,
                                           share_classified_fortis=round(float(np.mean([r.get("_pred") == "fortis" for r in rr if "_pred" in r])), 4)
                                           if any("_pred" in r for r in rr) else None)
    for k, v in list(b.items()):
        pos, cat = k.split("|")[0], k.split("_")[-1]
        rr = [r for r in rows if r["series"] == "lenis" and r["category"] == cat and r["position"] == pos and r["exclude_reason"] == ""
              and r["f0_onset_st_z"] is not None]
        v["median_f0_w1_z"] = round(float(np.median([r["f0_onset_st_z"] for r in rr])), 3) if rr else None
    # 참고: 철자·표면이 모두 경음 / 모두 평음인 토큰 (같은 위치)
    for pos in ("initial_after_pause", "initial_no_pause"):
        for cat in ("lenis", "fortis"):
            rr = [r for r in rows if r["series"] == cat and r["category"] == cat and r["position"] == pos and r["exclude_reason"] == ""]
            fz = [r["f0_onset_st_z"] for r in rr if r["f0_onset_st_z"] is not None]
            b[f"ref_{pos}|spelling_surface_{cat}"] = dict(n=len(rr), median_vot_a=round(float(np.median([r["vot_landmark_ms"] for r in rr])), 1) if rr else None,
                                                         median_vot_av15=round(float(np.median([r["vot_autovot_ms"] for r in rr if r["vot_autovot_ms"] is not None])), 1) if rr else None,
                                                         median_f0_w1_z=round(float(np.median(fz)), 3) if fz else None)
    # (c) 유성 환경 규칙 vs 폐쇄 구간 유성 비율 (medial 표면 평음)
    c = {}
    for ctx in ("voiced", "voiceless"):
        rr = [r for r in rows if r["category"] == "lenis" and r["position"] == "medial" and r["voiced_context"] == ctx
              and r["closure_voicing"] is not None and r["exclude_reason"] in ("", "no_burst")]
        v = np.array([r["closure_voicing"] for r in rr])
        c[ctx] = dict(n=len(rr), median_closure_voicing=round(float(np.median(v)), 3) if len(v) else None,
                      share_ge_0_5=round(float((v >= 0.5).mean()), 4) if len(v) else None)
    # 표면 평음에는 무성 환경이 없다(장애음 뒤 평음은 g2pk2 가 경음으로 바꿈) → 같은 어중의 표면 경·격음을 무성 쪽 기준으로
    for cat in ("fortis", "aspirated"):
        rr = [r for r in rows if r["category"] == cat and r["position"] == "medial" and r["closure_voicing"] is not None
              and r["exclude_reason"] in ("", "no_burst")]
        v = np.array([r["closure_voicing"] for r in rr])
        c["ref_medial_surface_" + cat] = dict(n=len(rr), median_closure_voicing=round(float(np.median(v)), 3) if len(v) else None,
                                              share_ge_0_5=round(float((v >= 0.5).mean()), 4) if len(v) else None)
    vv = c["voiced"]
    vl = dict(n=c["ref_medial_surface_fortis"]["n"] + c["ref_medial_surface_aspirated"]["n"],
              share_ge_0_5=((c["ref_medial_surface_fortis"]["share_ge_0_5"] or 0) * c["ref_medial_surface_fortis"]["n"]
                            + (c["ref_medial_surface_aspirated"]["share_ge_0_5"] or 0) * c["ref_medial_surface_aspirated"]["n"])
              / max(1, c["ref_medial_surface_fortis"]["n"] + c["ref_medial_surface_aspirated"]["n"]))
    if vv["n"] and vl["n"]:
        agree = (vv["share_ge_0_5"] * vv["n"] + (1 - vl["share_ge_0_5"]) * vl["n"]) / (vv["n"] + vl["n"])
        c["rule_acoustic_agreement"] = round(float(agree), 4)
        c["agreement_def"] = "유성 환경 표면 평음 → 비율 ≥ 0.5, 어중 표면 경·격음 → 비율 < 0.5 를 일치로 센 비율(표면 평음에는 무성 환경이 없어 경·격음으로 대신함)"
    return dict(b_boundary_tensing_vs_pause=b, c_voicing_rule_vs_closure=c)


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    col = {"lenis": "#1b9e77", "aspirated": "#d95f02", "fortis": "#7570b3"}
    s = [r for r in rows if r["exclude_reason"] == "" and r["position"] == "initial_after_pause" and r["category"] in CATS]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (key, lab) in zip(axes, (("vot_landmark_ms", "VOT, landmark A v2 (ms)"), ("vot_autovot_ms", "VOT, AutoVOT 15 ms (ms)"))):
        for c in CATS:
            rr = [r for r in s if r["category"] == c and r[key] is not None and r["f0_onset_st_z"] is not None]
            ax.scatter([r[key] for r in rr], [r["f0_onset_st_z"] for r in rr], s=8, alpha=0.5, c=col[c], label=f"{c} (n={len(rr)})")
        ax.set_xlabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Onset F0 (W1, speaker z)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Post-pause word-initial stops, Zeroth dev + train sample (clean)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase2_vot_f0_scatter.pdf"))
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, pos in zip(axes, POS):
        data = [[r["vot_landmark_ms"] for r in rows if r["exclude_reason"] == "" and r["position"] == pos and r["category"] == c] for c in CATS]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks([1, 2, 3], [f"{c}\nn={len(d)}" for c, d in zip(CATS, data)], fontsize=8)
        ax.set_title(pos.replace("_", " "), fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("VOT, landmark A v2 (ms)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase2_vot_by_category.pdf"))
    plt.close(fig)


def whisper_cer():
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from textnorm import normalize
    from rapidfuzz.distance import Levenshtein
    man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")}
    out = {}
    hyp = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "stt", "wl3", "clean", "hyp.jsonl"), encoding="utf-8")}
    dv = [i for i, d in man.items() if d["dataset"] == "zeroth" and d["split"] == "dev"]
    D = N = 0
    for i in dv:
        r, h = normalize(man[i]["ref"]), normalize(hyp[i]["hyp"])
        D += Levenshtein.distance(r, h)
        N += len(r)
    out["zeroth_dev_200"] = dict(cer=round(D / N, 5), n_utts=len(dv))
    tr = {json.loads(l)["id"]: json.loads(l)["ref"] for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_ref.jsonl"), encoding="utf-8")}
    th = {}
    for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_stt", "hyp.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        if d.get("status") == "ok":
            th[d["id"]] = d["hyp"]
    D = N = 0
    for i, r in tr.items():
        if i in th:
            rr, hh = normalize(r), normalize(th[i])
            D += Levenshtein.distance(rr, hh)
            N += len(rr)
    out["zeroth_train_sample"] = dict(cer=round(D / N, 5), n_utts=len(th), n_failed=len(tr) - len(th))
    s1 = json.load(open(os.path.join(ROOT, "results", "v2", "phase1", "summary.json"), encoding="utf-8"))
    for k in ("wl3|clean|test", "wl3|clean|dev"):
        if k in s1["by_layer"]:
            out["v1_summary_" + k.replace("|", "_")] = s1["by_layer"][k]["all"]["cer"]
    out["note"] = "CER = 공백 포함 정규화 문자열 Levenshtein 합 / 정답 길이 합(M1 과 같은 식). v1_summary 값은 V1 이 두 데이터셋(Zeroth+FLEURS)을 합친 층 값일 수 있어 직접 비교용이 아니다."
    return out


def recount_v1():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "v2", "phase1", "confusions.csv"), encoding="utf-8")))
    out = {}
    for lay in ("wl3|clean", "wl3t|clean"):
        for sp in ("test", "dev"):
            a = sum(1 for r in rows if r["layer"] == lay and r["split"] == sp and r["error_class"] in ("series_onset", "series_onset+coda"))
            b = sum(1 for r in rows if r["layer"] == lay and r["split"] == sp and r["error_class"].startswith("series_onset"))
            out[f"{lay}|{sp}"] = dict(v1_definition=a, incl_series_onset_plus_vowel=b)
    out["cause"] = "turn 105 재집계는 error_class 가 series_onset 으로 시작하는 것을 모두 셌다(series_onset+vowel 포함). V1(phase1_run.py SERIES_CLASSES)은 series_onset·series_onset+coda 만 센다."
    return out


def main():
    global OUT, FIG
    if "--out" in sys.argv:
        OUT = sys.argv[sys.argv.index("--out") + 1]
        FIG = os.path.join(OUT, "figures")
    rows = load()
    meta = json.load(open(os.path.join(OUT, "measure_meta.json"), encoding="utf-8"))
    ag, kept = agreement(rows)
    ag.update(command=".venv/bin/python scripts/v2/phase2_analyze.py", git_commit=git_head())
    json.dump(ag, open(os.path.join(OUT, "agreement.json"), "w"), ensure_ascii=False, indent=1)
    clf, q4, data = classifier(rows)
    rep = replication(rows)
    rep.update(command=".venv/bin/python scripts/v2/phase2_analyze.py", git_commit=git_head())
    json.dump(rep, open(os.path.join(OUT, "replication.json"), "w"), ensure_ascii=False, indent=1)
    v1 = v1_handover(rows)
    figures(rows)
    utts = meta["utts"]
    excl = {}
    for c in CATS + ("other",):
        for p in POS:
            rr = [r for r in rows if (r["category"] or "unmapped") == c and r["position"] == p] if c != "other" else \
                [r for r in rows if r["category"] not in CATS and r["position"] == p]
            cnt = Counter(r["exclude_reason"] or "kept" for r in rr)
            excl[f"{c}|{p}"] = dict(n=len(rr), kept=cnt.get("kept", 0), excluded_share=round(1 - cnt.get("kept", 0) / len(rr), 4) if rr else None,
                                   reasons={k: v for k, v in cnt.items() if k != "kept"})
    zinfo = meta["speaker_z_ref"]
    summ = dict(
        command=".venv/bin/python scripts/v2/phase2_measure.py && .venv/bin/python scripts/v2/phase2_analyze.py",
        git_commit=git_head(), rules_commit="2388c8a", measurer_commit="03a29df",
        n_utts=len(utts), n_utts_by_split=dict(Counter(u["split"] for u in utts)),
        align_fail_rate=round(1 - sum(u["aligned"] for u in utts) / len(utts), 4),
        utt_word_rebundle_fail_rate=round(1 - sum((u.get("word_match") or 0) for u in utts) / len(utts), 4),
        word_map_fail_rate=(lambda m: round(m["words"]["failed"] / (m["words"]["failed"] + m["words"]["ok"]), 4) if m else None)(
            json.load(open(os.path.join(OUT, "map_fail_breakdown.json"), encoding="utf-8")) if os.path.exists(os.path.join(OUT, "map_fail_breakdown.json")) else None),
        word_map_fail_note="utt_word_rebundle_fail_rate = MFA 형태소 단어를 어절로 다시 묶지 못한 발화 비율(정렬 실패와 같음). word_map_fail_rate = 토큰이 있는 어절 중 파열 토큰 대응에 실패한 어절 비율(map_fail_breakdown.json)",
        n_tokens=len(rows), n_tokens_by_category_position={f"{c}|{p}": sum(1 for r in rows if r["category"] == c and r["position"] == p) for c in CATS for p in POS},
        exclusion=excl, exclusion_reason_counts=dict(Counter(r["exclude_reason"] or "kept" for r in rows)),
        speakers=dict(n=len(zinfo), below_f0_floor_30=[k for k, v in zinfo.items() if v["n"] < 30],
                      f0mid_per_speaker_min=min(v["n"] for v in zinfo.values()), f0mid_per_speaker_median=float(np.median([v["n"] for v in zinfo.values()]))),
        agreement=dict(n=ag["n"], mae_ms=ag["mae_ms"], pearson_r=ag["pearson_r"], by_category={c: {k: ag["by_category"][c].get(k) for k in ("n", "mae_ms", "pearson_r", "mean_diff_av_minus_a_ms")} for c in CATS}),
        replication=rep["final"], replication_file="results/v2/phase2/replication.json",
        ceiling_classifier=dict(clf, error_tokens=q4),
        v1_handover=v1, whisper_cer=whisper_cer(), v1_recount=recount_v1(),
        test_policy="D-V2-3: test 오디오는 재지 않았다. results/v2/phase2/test/ 없음. test 명세는 reports/phase2_plan.md §11.")
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(dict(agreement={k: ag[k] for k in ("n", "mae_ms", "pearson_r")}, final=rep["final"],
                          clf={k: clf[k].get("accuracy") for k in ("initial_after_pause", "other")}, q4=q4["all"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
