#!/usr/bin/env python3
"""V3 turn 109: 사전등록 전에 하는 검정력 모의. **dev+train 값만 쓴다** — test 오디오·test 결과 파일을 열지 않는다.

(a) Q4 주 검정(phase2_plan §11-4): (표면 범주, 위치) 층 안 AUC 를 오류 수로 가중 평균, 층 안 순열, 단측(오류 쪽 확신도가 낮음), α=0.05.
    - 확신도 = 넓힌 음소판(results/v2/phase2/ext_phoneset/tokens.csv) dev+train 토큰의 화자 묶음 5겹 교차검증 밖 사후확률
      (phase2_robust.cv_post 그대로, 두 단서). test 에서는 고정 계수를 쓰므로 «학습에 안 쓴 화자에 적용한 값»으로 근사한다.
    - 자료 생성: 정답 토큰은 층별 dev+train 정답 토큰 확신도에서 복원추출. 오류 토큰은 dev+train 오류 토큰의 층 구성에서 층을 뽑고,
      그 층 정답 분포의 분위 u ~ Beta(1, b) 위치 값을 쓴다. 이때 참 AUC = P(정답 > 오류) = b/(1+b) (층마다 같음).
    - 판정: 순열(정확 판, 1,000회) — 일부 격자 / 정규 근사(동점 보정 Mann–Whitney 분산) — 전 격자. 두 방법을 같은 자료에서 대조한다.
    - 화자 군집 귀무 점검: dev+train 화자 10명을 «test 화자»로 뽑고, 오류를 그중 k 명의 실제 정답 토큰에서만 뽑아(참 효과 0)
      층 안 순열이 화자 집중만으로 기각하는 비율(1종 오류)을 본다.
(b) RQ4: 비겹침 839발화(Zeroth 10화자 × 45.7 + FLEURS 382, 구조만 흉내 — test 내용은 안 읽음)에서 두 조건(A, B)의
    기회당 오류율 차를 군집 부트스트랩(데이터셋 안 층화, Zeroth = 화자, FLEURS = 발화) 95% CI 로 가를 때의 최소 검출 상대 감소.
    - 기회 수/발화, 기저율은 V1 dev 값(results/v2/phase1/summary.json, dev 키만 읽음).
    - B 의 오류 = A 오류 중 (1−p_fix) 가 남고 + 새 오류 Poisson(λ·p_new). 순 상대 감소 δ = p_fix − p_new.

재현: ./.venv/bin/python scripts/v2/prereg_power.py
출력: results/v2/prereg_power/power.json
"""
import json, math, os, subprocess, sys, time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "v2"))
import phase2_analyze as A  # noqa: E402
import phase2_robust as RB  # noqa: E402

OUT = os.path.join(ROOT, "results", "v2", "prereg_power")
CATS = RB.CATS
SEED = 20261126
Q = float(os.environ.get("PREREG_POWER_SCALE", "1"))   # 연기 시험용 반복 축소(본 실행은 1)
N_ZEROTH_TEST_UTT = 457      # 인벤토리 값(파일 수). 내용은 읽지 않는다.
N_FLEURS_TEST_UTT = 382
N_ZEROTH_TEST_SPK = 10
N_DEVTRAIN_UTT = 1162        # V2 본 측정 발화 수(measure_meta.json)


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def guard_no_test(path):
    """이 스크립트가 여는 파일에 test 산출물이 없음을 강제한다."""
    rel = os.path.relpath(path, ROOT)
    assert "/test/" not in rel and not rel.startswith("data/audio"), rel


# ------------------------------------------------------------------ 통계 도구
def avg_ranks(v):
    order = v.argsort(kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv], cnt


def strat_stat(strata):
    """strata: list of (err_vals, ok_vals). 반환 (가중 AUC, 정규근사 z, 단측 p, 층 목록(순위·ne)).
    AUC = P(ok > err) + 0.5 P(=) — phase2_analyze.auc(err, ok) 와 같은 방향."""
    num, W, var = 0.0, 0, 0.0
    packs = []
    for e, o in strata:
        ne, no = len(e), len(o)
        if ne == 0 or no == 0:
            continue
        v = np.concatenate([e, o])
        r, cnt = avg_ranks(v)
        n = ne + no
        u_ok = r[ne:].sum() - no * (no + 1) / 2          # ok 가 err 보다 큰 쌍 수
        auc = u_ok / (ne * no)
        tie = (cnt ** 3 - cnt).sum() / (n * (n - 1)) if n > 1 else 0.0
        var_u = ne * no / 12.0 * ((n + 1) - tie)
        num += auc * ne
        W += ne
        var += (ne ** 2) * var_u / (ne * no) ** 2
        packs.append((r, ne, no))
    if W == 0:
        return None, None, None, packs, 0
    T = num / W
    sd = math.sqrt(var) / W
    z = (T - 0.5) / sd if sd > 0 else 0.0
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return T, z, p, packs, W


def perm_p(packs, W, T, rng, nperm):
    """층 안에서 정오 라벨을 섞는 순열(순위는 고정, err 자리를 무작위로)."""
    tot = np.zeros(nperm)
    for r, ne, no in packs:
        n = ne + no
        idx = rng.random((nperm, n)).argpartition(ne - 1, axis=1)[:, :ne] if ne < n else np.tile(np.arange(n), (nperm, 1))
        s_err = r[idx].sum(axis=1)
        u_ok = (r.sum() - s_err) - no * (no + 1) / 2
        tot += (u_ok / (ne * no)) * ne
    return (int((tot / W >= T - 1e-12).sum()) + 1) / (nperm + 1)


def mc_ci(k, n):
    p = k / n
    h = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
    return [round(max(0.0, p - h), 4), round(min(1.0, p + h), 4)]


# ------------------------------------------------------------------ (a) Q4
def q4():
    A.OUT = os.path.join(ROOT, "results", "v2", "phase2", "ext_phoneset")
    guard_no_test(os.path.join(A.OUT, "tokens.csv"))
    rows = A.load()
    assert {r["split"] for r in rows} <= {"dev", "train"}, "dev/train 이외 토큰"
    res_dev, data = RB.err_tokens(rows)           # OOF 확신도(_amb_both) 를 data 에 붙인다
    ev = [r for r in data if r["whisper_correct"] in ("0", "1")]
    err = [r for r in ev if r["whisper_correct"] == "0"]
    ok = [r for r in ev if r["whisper_correct"] == "1"]
    pools = defaultdict(list)
    for r in ok:
        pools[(r["category"], r["position"])].append(r["_amb_both"])
    pools = {k: np.sort(np.array(v)) for k, v in pools.items()}
    ok_comp = Counter((r["category"], r["position"]) for r in ok)
    err_comp = Counter((r["category"], r["position"]) for r in err if (r["category"], r["position"]) in pools)
    keys = sorted(pools)
    p_ok = np.array([ok_comp[k] for k in keys], float); p_ok /= p_ok.sum()
    ek = sorted(err_comp)
    p_err = np.array([err_comp[k] for k in ek], float); p_err /= p_err.sum()
    n_ok_test = int(round(len(ok) * N_ZEROTH_TEST_UTT / N_DEVTRAIN_UTT))

    def draw(rng, n_err, auc_true):
        b = auc_true / (1 - auc_true)
        ne = Counter(rng.choice(len(ek), size=n_err, p=p_err))
        no = rng.multinomial(n_ok_test, p_ok)
        strata = []
        for i, k in enumerate(keys):
            pool = pools[k]
            o = rng.choice(pool, size=no[i], replace=True)
            j = ek.index(k) if k in ek else None
            m = ne.get(j, 0) if j is not None else 0
            u = rng.beta(1.0, b, size=m) if m else np.array([])
            e = np.quantile(pool, u) if m else np.array([])
            strata.append((e, o))
        return strata

    rng = np.random.default_rng(SEED)
    # 정확 판(순열) vs 정규 근사 — 같은 자료
    exact = []
    for n_err in (21, 15):
        for auc_true in (0.5, 0.595, 0.65, 0.70, 0.75):
            reps, nperm = max(5, int(1000 * Q)), 1000
            k_perm = k_norm = 0
            t0 = time.time()
            for _ in range(reps):
                T, z, p, packs, W = strat_stat(draw(rng, n_err, auc_true))
                if T is None:
                    continue
                k_norm += p < 0.05
                k_perm += perm_p(packs, W, T, rng, nperm) < 0.05
            exact.append(dict(n_err=n_err, auc_true=auc_true, reps=reps, nperm=nperm,
                              reject_perm=round(k_perm / reps, 4), reject_perm_mc95=mc_ci(k_perm, reps),
                              reject_normal=round(k_norm / reps, 4), reject_normal_mc95=mc_ci(k_norm, reps),
                              seconds=round(time.time() - t0, 1)))
            print("exact", exact[-1], flush=True)
    # 전 격자(정규 근사)
    grid = []
    for n_err in (8, 10, 12, 15, 18, 21, 25, 30, 44):
        for auc_true in (0.5, 0.55, 0.595, 0.62, 0.65, 0.70, 0.75, 0.80):
            reps = max(5, int(2000 * Q))
            k = 0
            for _ in range(reps):
                T, z, p, packs, W = strat_stat(draw(rng, n_err, auc_true))
                k += (T is not None) and p < 0.05
            grid.append(dict(n_err=n_err, auc_true=auc_true, reps=reps, power_normal=round(k / reps, 4), mc95=mc_ci(k, reps)))
    mde = {}
    for n_err in sorted({g["n_err"] for g in grid}):
        ok80 = [g["auc_true"] for g in grid if g["n_err"] == n_err and g["auc_true"] > 0.5 and g["power_normal"] >= 0.8]
        mde[str(n_err)] = min(ok80) if ok80 else "> 0.80"
    # 화자 집중 귀무(효과 0)
    spk_tok = defaultdict(list)
    for r in ok:
        spk_tok[r["speaker"]].append(r)
    spks = sorted(spk_tok)
    clus = []
    for k_spk in (2, 3, 5, 10):
        for n_err in (21,):
            reps, nperm = max(5, int(1000 * Q)), 1000
            kp = 0
            for _ in range(reps):
                chosen = list(rng.choice(spks, size=N_ZEROTH_TEST_SPK, replace=False))
                toks = [t for s in chosen for t in spk_tok[s]]
                err_spk = set(chosen[:k_spk])
                cand = [i for i, t in enumerate(toks) if t["speaker"] in err_spk and (t["category"], t["position"]) in err_comp]
                w = np.array([err_comp[(toks[i]["category"], toks[i]["position"])] / ok_comp[(toks[i]["category"], toks[i]["position"])] for i in cand])
                pick = set(rng.choice(cand, size=min(n_err, len(cand)), replace=False, p=w / w.sum()))
                st = defaultdict(lambda: ([], []))
                for i, t in enumerate(toks):
                    st[(t["category"], t["position"])][0 if i in pick else 1].append(t["_amb_both"])
                T, z, p, packs, W = strat_stat([(np.array(e), np.array(o)) for e, o in st.values()])
                if T is not None:
                    kp += perm_p(packs, W, T, rng, nperm) < 0.05
            clus.append(dict(test_speakers=N_ZEROTH_TEST_SPK, error_speakers=k_spk, n_err=n_err, reps=reps, nperm=nperm,
                             type1_perm=round(kp / reps, 4), mc95=mc_ci(kp, reps)))
            print("cluster-null", clus[-1], flush=True)
    dev_pilot = dict(n_error=res_dev["n_error"], n_correct=res_dev["n_correct"], error_by_split=res_dev["error_by_split"],
                     stratified_auc=res_dev["matched_position_category"]["stratified_auc"],
                     perm_p_one_sided=res_dev["matched_position_category"]["perm_p_one_sided"],
                     n_error_used=res_dev["matched_position_category"]["n_error_used"],
                     unstratified_auc_both=res_dev["auc_both"])
    return dict(
        design="층 = (표면 범주, 위치). 층 안 AUC 를 오류 수로 가중 평균, 단측(오류 쪽 확신도가 낮음), α=0.05",
        confidence="넓힌 음소판 dev+train, 위치 그룹별 화자 묶음 5겹 OOF 사후확률(정답 범주), 두 단서(VOT A v2, F0 W1 z)",
        dev_train_pilot_ext_phoneset=dev_pilot,
        dev_train_pilot_note="개발값(pilot). 본 판(§10.1) 개발값은 0.595(p=0.049, 오류 25, robustness.json). 넓힌 판 값은 이 파일에서 다시 계산.",
        error_strata_used=[f"{k[0]}|{k[1]}" for k in ek], error_strata_share=[round(x, 4) for x in p_err],
        n_correct_test_assumed=n_ok_test,
        n_correct_test_rule=f"dev+train 정답 토큰 {len(ok)} × {N_ZEROTH_TEST_UTT}/{N_DEVTRAIN_UTT}(발화 수 비) — test 토큰 수는 측정 전이라 모름",
        effect_model="오류 확신도 = 그 층 정답 분포의 분위 u ~ Beta(1, b), 참 AUC = b/(1+b)",
        exact_vs_normal=exact, grid_normal=grid, mde80_auc_by_n_err=mde, speaker_cluster_null=clus)


# ------------------------------------------------------------------ (b) RQ4
def rq4():
    p1 = os.path.join(ROOT, "results", "v2", "phase1", "summary.json")
    guard_no_test(p1)
    s = json.load(open(p1, encoding="utf-8"))
    dev = {k: v for k, v in s["by_layer"].items() if k.endswith("|dev")}
    coda = {k: v for k, v in s["post_hoc_turn103"]["coda_split"].items() if k.endswith("|dev")}
    opp = {}
    for ds, n_utt in (("zeroth", 200), ("fleurs", 226)):
        a = dev["wl3|clean|dev"][ds]
        opp[ds] = dict(series=a["series_per_opp_spelling"]["den"] / n_utt, coda=a["coda_diff_per_coda_opp"]["den"] / n_utt)
    bases = []
    for lay in ("wl3|clean", "wl3t|clean", "wl3|noisy", "wl3t|noisy"):
        a = dev[lay + "|dev"]["all"]["series_per_opp_spelling"]
        bases.append(dict(metric="series_per_opp_spelling", source=f"V1 dev {lay}", rate=a["num"] / a["den"], num=a["num"], den=a["den"]))
        c = coda[lay + "|dev"]["coda_sub_per_coda_opp"]
        bases.append(dict(metric="coda_sub_per_coda_opp", source=f"V1 dev {lay}", rate=c["num"] / c["den"], num=c["num"], den=c["den"]))
    for r in (0.005, 0.01):
        bases.append(dict(metric="series_per_opp_spelling", source=f"가정(whisper-small 미세조정 기저율 미상, {r:.1%})", rate=r, num=None, den=None))
    rng = np.random.default_rng(SEED + 1)
    nz, nf = N_ZEROTH_TEST_UTT, N_FLEURS_TEST_UTT
    spk_of = np.repeat(np.arange(N_ZEROTH_TEST_SPK), int(math.ceil(nz / N_ZEROTH_TEST_SPK)))[:nz]
    deltas = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    out = []
    REPS, B = max(5, int(400 * Q)), 500
    for base in bases:
        key = "series" if base["metric"].startswith("series") else "coda"
        for cv in (0.0, 1.0):
            for p_new in (0.1, 0.3):
                row = dict(metric=base["metric"], source=base["source"], base_rate=round(base["rate"], 6),
                           speaker_cv=cv, p_new=p_new, reps=REPS, B=B, power={})
                for d in deltas:
                    p_fix = d + p_new
                    if p_fix > 1:
                        continue
                    hit = 0
                    for _ in range(REPS):
                        oz = rng.poisson(opp["zeroth"][key], nz)
                        of = rng.poisson(opp["fleurs"][key], nf)
                        mult = rng.gamma(1 / cv ** 2, cv ** 2, N_ZEROTH_TEST_SPK) if cv > 0 else np.ones(N_ZEROTH_TEST_SPK)
                        lz, lf = base["rate"] * oz * mult[spk_of], base["rate"] * of
                        az, af = rng.poisson(lz), rng.poisson(lf)
                        bz = rng.binomial(az, 1 - p_fix) + rng.poisson(lz * p_new)
                        bf = rng.binomial(af, 1 - p_fix) + rng.poisson(lf * p_new)
                        # 군집 합
                        cz_a = np.bincount(spk_of, weights=az, minlength=N_ZEROTH_TEST_SPK)
                        cz_b = np.bincount(spk_of, weights=bz, minlength=N_ZEROTH_TEST_SPK)
                        cz_o = np.bincount(spk_of, weights=oz, minlength=N_ZEROTH_TEST_SPK)
                        wz = rng.multinomial(N_ZEROTH_TEST_SPK, np.full(N_ZEROTH_TEST_SPK, 1 / N_ZEROTH_TEST_SPK), size=B)
                        wf = rng.multinomial(nf, np.full(nf, 1 / nf), size=B)
                        num = wz @ (cz_a - cz_b) + wf @ (af - bf)
                        den = wz @ cz_o + wf @ of
                        diff = num / np.maximum(den, 1)
                        lo = np.quantile(diff, 0.025)
                        hit += lo > 0
                    row["power"][str(d)] = round(hit / REPS, 3)
                ok80 = [float(k) for k, v in row["power"].items() if v >= 0.8]
                row["mde80_relative_reduction"] = min(ok80) if ok80 else "> 0.9"
                row["mde80_absolute_pp"] = round(min(ok80) * base["rate"] * 100, 4) if ok80 else None
                out.append(row)
                print("rq4", row["source"], row["metric"], cv, p_new, row["mde80_relative_reduction"], flush=True)
    return dict(
        structure=f"Zeroth {N_ZEROTH_TEST_SPK}화자 × {nz / N_ZEROTH_TEST_SPK:.1f}발화 + FLEURS {nf}발화(각 발화 = 군집). 발화당 기회 수 ~ Poisson(V1 dev 평균)",
        opportunities_per_utt_dev=opp,
        event_model="A ~ Poisson(rate·기회·화자배수), B = Binomial(A, 1−p_fix) + Poisson(rate·기회·화자배수·p_new); 순 상대 감소 δ = p_fix − p_new",
        speaker_cv_note="화자 배수 ~ Gamma(평균 1, CV). dev 사건이 화자당 0~2건이라 CV 를 추정할 수 없어 0 과 1 두 가정만 둔다",
        test_rule="(A−B) 기회당 오류율 차의 군집 부트스트랩(데이터셋 안 층화) 95% 백분위 CI 하한 > 0",
        caveats=["Zeroth 군집 10개 부트스트랩은 분산을 작게 잡는 경향(소군집) → 실제 검출 한계는 이 값보다 높을 수 있다",
                 "시드 여러 개 평균은 학습 잡음을 줄이지만 평가셋 표본 잡음은 줄이지 않는다 — 이 모의는 평가셋 표본 잡음만 본다",
                 "whisper-small 미세조정 모델의 기저율은 아무도 모른다. V1 dev 값은 large-v3(wl3)·turbo(wl3t) 값이다"],
        scenarios=out)


def main():
    global OUT
    if Q != 1:
        OUT = os.path.join(os.environ.get("TMPDIR", "/tmp"), "prereg_power_smoke")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = dict(command=".venv/bin/python scripts/v2/prereg_power.py", scale=Q, git_commit=git_head(), seed=SEED,
               data_policy="dev+train 만. 읽은 파일: results/v2/phase2/ext_phoneset/tokens.csv(split ∈ {dev, train} 단언), "
                           "results/v2/phase1/summary.json 의 '|dev' 키. test 오디오·test 토큰·test 결과 값은 읽지 않는다. "
                           "test 쪽에서 쓴 것은 발화 수 457·382 와 화자 수 10(인벤토리) 뿐.",
               q4=q4(), rq4=rq4())
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "power.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("wrote", os.path.join(OUT, "power.json"), res["seconds"], "s")


if __name__ == "__main__":
    main()
