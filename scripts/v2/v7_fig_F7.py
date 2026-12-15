#!/usr/bin/env python3
"""F7 RQ4 확증 6대비 숲 그림. 출처 results/v2/finetune/stats/rq4_confirm.json (confirmatory, decision_ci).
레퍼런스: 숲 그림 관례(갤러리에 해당 형태 없음 — 계수·대비 비교는 점+CI 가 결론을 바로 보여 준다).
K3s·K3c 는 prereg_deviations 편차 2(문서 정의 우선): K1 미기각이라 가중 0 — «not tested», 값은 기술(빈 회색 점)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt

c = json.load(open(os.path.join(S.ROOT, "results/v2/finetune/stats/rq4_confirm.json"), encoding="utf-8"))
C = c["confirmatory"]
NAME = {"std": "standard", "aux": "head", "f0": "F0", "aux_shuf": "shuffled"}
MET = {"ser": "series", "coda_sub": "coda"}
order = ["K1s", "K1c", "K2s", "K2c", "K3s", "K3c"]
S.style()
fig, ax = plt.subplots(figsize=(S.SINGLE, 2.5), layout="constrained")
vals = []
for y, K in enumerate(order):
    r = C[K]
    est = 100 * r["rel_reduction"]; lo, hi = [100 * x for x in r["decision_ci"]]
    assert abs(r["rel_reduction"] - (1 - r["rate_B"] / r["rate_A"])) < 1e-9
    tested = not K.startswith("K3")
    col = S.OI["blue"] if tested else S.GREY
    ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o" if tested else "D", mfc=col if tested else "white",
                mec=col, ecolor=col, elinewidth=0.9, ms=4.5)
    vals += [est, lo, hi]
lab = [f"{NAME[C[K]['B']]} vs {NAME[C[K]['A']]}, {MET[C[K]['metric'][0]]}" + ("" if not K.startswith("K3") else "*") for K in order]
ax.set_yticks(range(len(order)), lab, fontsize=7)
ax.axvline(0, color="black", lw=0.6)
ax.axvline(20, color=S.OI["vermillion"], ls="--", lw=0.8)
ax.text(19.3, -0.55, "effect size\nof interest\n20%", color=S.OI["vermillion"], fontsize=7, ha="right", va="top")
ax.set_xlim(-25, 25)
ax.set_xticks([-20, -10, 0, 10, 20])
ax.set_xlabel("Relative reduction (%)")
ax.text(-24, len(order) - 0.55, "← worse", fontsize=7, color=S.GREY, va="bottom")
ax.text(18.5, len(order) - 0.55, "better →", fontsize=7, color=S.GREY, va="bottom", ha="right")
ax.text(1.0, -0.30, "* not tested (weight 0); descriptive", transform=ax.transAxes, ha="right", fontsize=7, color=S.GREY)
ax.set_ylim(len(order) - 0.5, -0.9)
ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
S.describe("F7 est/lo/hi (%)", vals)
ups = [100 * C[K]["decision_ci"][1] for K in order]
assert max(ups) < 20 and min(100 * C[K]["decision_ci"][0] for K in order) > -25
k2 = 100 * C["K2s"]["rel_reduction"]
assert k2 < 0
print(f"캡션 후보: None of the four tested contrasts (K1, K2) was rejected, and every decision interval, including the two untested K3 contrasts "
      f"(weight 0, descriptive), excluded a 20% reduction (upper limits {min(ups):.1f}–{max(ups):.1f}%). Negative values mean more errors than the "
      f"comparator: with the F0 adapter, series confusions were {abs(k2):.1f}% more frequent than with standard fine-tuning "
      "(point estimate; 10 h, 3 seeds; this direction was not tested).")
S.save(fig, "v7_F7_rq4_contrasts")
