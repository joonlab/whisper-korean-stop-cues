#!/usr/bin/env python3
"""V3 turn 111: RQ3 단서 비중의 «자연 척도»와 조작 격자 범위. dev+train 만(캐시 수정 재측정 results/v2/phase2/cachefix_ext).

대상: position = initial_after_pause, exclude_reason 빈칸, category ∈ {lenis, aspirated}, vot_landmark_ms·f0_onset_w1_hz 있음.
값
  VOT   = vot_landmark_ms (A v2, 조작 확인에 쓰는 같은 측정기)
  F0c   = 화자 중심 반음: 12·log2(f0_onset_w1_hz/100) − 그 화자 모음 중간 F0 반음 평균(measure_meta speaker_z_ref.mean_st)
  F0tok = 토큰 안 반음 차: 12·log2(f0_onset_w1_hz / f0_mid_hz)  (화자 ID 없이 계산, FLEURS 참고용)
통계: 범주별 중앙값·분위(5·25·75·95)·SD·MAD, 격−평 중앙값 차, 범주 안 합동 SD, 화자 군집 부트스트랩 B=10,000(시드 20261126) 95% 백분위.
격자 제안 규칙(사전 고정):
  VOT 7단계 = 평 5분위 ~ 격 95분위를 7등분해 5 ms 단위로 반올림
  F0 이동 5단계 = ±G, ±G/2, 0. G = (격−평 중앙값 차 + 범주 안 합동 SD) 를 0.5 반음 단위로 올림
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/natural_scale.py → results/v2/prereg_scale/natural_scale.json
"""
import csv, json, math, os, subprocess
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "results", "v2", "phase2", "cachefix_ext")
OUT = os.path.join(ROOT, "results", "v2", "prereg_scale")
SEED, B = 20261126, 10000


def f(x):
    try:
        return float(x)
    except Exception:  # noqa
        return None


def main():
    meta = json.load(open(os.path.join(SRC, "measure_meta.json"), encoding="utf-8"))
    zref = meta["speaker_z_ref"]
    rows = []
    for r in csv.DictReader(open(os.path.join(SRC, "tokens.csv"), encoding="utf-8")):
        assert r["split"] in ("dev", "train")
        if r["position"] != "initial_after_pause" or r["exclude_reason"] or r["category"] not in ("lenis", "aspirated"):
            continue
        v, f1, fm = f(r["vot_landmark_ms"]), f(r["f0_onset_w1_hz"]), f(r["f0_mid_hz"])
        mu = zref.get(r["speaker"], {}).get("mean_st")
        if v is None or f1 is None or mu is None:
            continue
        rows.append(dict(spk=r["speaker"], cat=r["category"], VOT=v, F0c=12 * math.log2(f1 / 100.0) - mu,
                         F0tok=(12 * math.log2(f1 / fm)) if fm else None))

    def summ(vals):
        a = np.array([x for x in vals if x is not None])
        q = np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])
        return dict(n=int(len(a)), median=round(float(q[2]), 3), q05=round(float(q[0]), 3), q25=round(float(q[1]), 3),
                    q75=round(float(q[3]), 3), q95=round(float(q[4]), 3), sd=round(float(a.std(ddof=1)), 3),
                    mad_sd=round(float(1.4826 * np.median(np.abs(a - q[2]))), 3))

    def stat(rr, key):
        L = [r[key] for r in rr if r["cat"] == "lenis" and r[key] is not None]
        A = [r[key] for r in rr if r["cat"] == "aspirated" and r[key] is not None]
        if not L or not A:
            return None
        d = float(np.median(A) - np.median(L))
        nl, na = len(L), len(A)
        sp = math.sqrt(((nl - 1) * np.var(L, ddof=1) + (na - 1) * np.var(A, ddof=1)) / (nl + na - 2))
        return d, sp

    by = defaultdict(list)
    for r in rows:
        by[r["spk"]].append(r)
    spks = sorted(by)
    rng = np.random.default_rng(SEED)
    res = dict(command=".venv/bin/python scripts/v2/natural_scale.py", git_commit=subprocess.run(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        source="results/v2/phase2/cachefix_ext/tokens.csv (dev+train, 캐시 수정 재측정)", n_tokens=len(rows), n_speakers=len(spks),
        n_by_category={c: sum(1 for r in rows if r["cat"] == c) for c in ("lenis", "aspirated")}, measures={})
    for key in ("VOT", "F0c", "F0tok"):
        d0, sp0 = stat(rows, key)
        bs_d, bs_sp = [], []
        for _ in range(B):
            pick = rng.choice(spks, size=len(spks), replace=True)
            rr = [r for s in pick for r in by[s]]
            x = stat(rr, key)
            if x:
                bs_d.append(x[0]); bs_sp.append(x[1])
        res["measures"][key] = dict(
            lenis=summ([r[key] for r in rows if r["cat"] == "lenis"]),
            aspirated=summ([r[key] for r in rows if r["cat"] == "aspirated"]),
            median_diff_asp_minus_len=round(d0, 3), median_diff_ci95=[round(float(np.quantile(bs_d, q)), 3) for q in (0.025, 0.975)],
            pooled_within_sd=round(sp0, 3), pooled_within_sd_ci95=[round(float(np.quantile(bs_sp, q)), 3) for q in (0.025, 0.975)],
            ratio_diff_over_within_sd=round(d0 / sp0, 3))
    v, fc = res["measures"]["VOT"], res["measures"]["F0c"]
    lo, hi = v["lenis"]["q05"], v["aspirated"]["q95"]
    vgrid = sorted({int(5 * round((lo + (hi - lo) * k / 6) / 5)) for k in range(7)})
    G = math.ceil((fc["median_diff_asp_minus_len"] + fc["pooled_within_sd"]) * 2) / 2
    res["grid_rule"] = "VOT 7단계 = 평 q05 ~ 격 q95 7등분(5 ms 반올림) · F0 ±G, ±G/2, 0, G = ceil_0.5(격−평 중앙값 차 + 범주 안 합동 SD) (F0c 기준)"
    res["grid"] = dict(vot_ms=vgrid, f0_shift_st=[-G, -G / 2, 0.0, G / 2, G], G=G)
    res["old_grid"] = dict(vot_ms=[10, 25, 40, 55, 70, 85, 100], f0_shift_st=[-3, -1.5, 0, 1.5, 3])
    res["old_grid_covers"] = dict(
        vot=bool(10 <= lo and 100 >= hi), f0=bool(3 >= fc["median_diff_asp_minus_len"]),
        note="F0: 평음 항목을 +3 반음 옮겨 격음 중앙값 위치에 닿는가(격−평 중앙값 차 ≤ 3) / VOT: 10~100 ms 가 평 q05~격 q95 를 덮는가")
    # turn 111 선택: 척도 = 범주 안 합동 SD(안정적). «격−평 중앙값 차» 단위는 VOT 차의 CI 가 너무 넓어(단위가 수십 배 흔들림) 기각.
    dv, dfc = v["ratio_diff_over_within_sd"], fc["ratio_diff_over_within_sd"]
    res["scale_units"] = dict(VOT_ms_per_unit=v["pooled_within_sd"], F0_st_per_unit=fc["pooled_within_sd"],
                              name="범주 안 자연 SD 1단위(dev+train 휴지 뒤 어두 평·격, 합동 SD)",
                              rejected_alternative=dict(name="격−평 중앙값 차 1단위", VOT_ms=v["median_diff_asp_minus_len"],
                                                        VOT_ci95=v["median_diff_ci95"], F0_st=fc["median_diff_asp_minus_len"]))
    res["ideal_observer_w_f0"] = dict(value=round(dfc / (dfc + dv), 4), d_prime_VOT=dv, d_prime_F0c=dfc,
                                      rule="d′ = 격−평 중앙값 차 / 범주 안 합동 SD. 등분산 정규 가정의 선형 판별에서 자연 SD 단위 가중치 ∝ d′")
    res["f0_level_vs_contour"] = dict(F0tok_median_diff=res["measures"]["F0tok"]["median_diff_asp_minus_len"],
                                      note="토큰 안 (시작부 − 모음 중간) 반음 차의 범주 차가 0 에 가깝다 → 범주 차는 모음 전체의 높이 차. 조작은 모음 전체를 고르게 옮긴다")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "natural_scale.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res["measures"][k]["median_diff_asp_minus_len"] for k in res["measures"]}), res["grid"], res["old_grid_covers"])


if __name__ == "__main__":
    main()
