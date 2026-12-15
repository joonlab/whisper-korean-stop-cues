#!/usr/bin/env python3
"""F12 자유 대 강제 디코딩(부록). 출처 results/v2/stats/rq3_free_decode.json(prespecified_secondary, 편차 5) cells_vot_by_f0.
칸(VOT 7 × F0 5 = 35)마다 x = 강제 디코딩 평균 σ(L), y = 자유 디코딩 격음 출력 비율(평음·격음 출력 중), 점 면적 ∝ 그 칸의
평음·격음 출력 수, 색 = F0 단계(cividis), 모양 = F0 단계. y = x 선. 칸 n·다른 범주 비율은 아래 줄 패널(other_rate)로 따로 본다.
레퍼런스: 표준 산점(갤러리 해당 없음) + checklist §2(그룹별 n·범위 출력, 칸 n 합 = 자극 수 assert)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open(os.path.join(S.ROOT, "results/v2/stats/rq3_free_decode.json"), encoding="utf-8"))["models"]
MODELS = [("whisper-small", "small"), ("whisper-large-v3", "large-v3"), ("whisper-large-v3-turbo", "large-v3-turbo")]
F0 = [-6.5, -3.25, 0.0, 3.25, 6.5]; VOT = [25, 40, 50, 60, 75, 85, 100]
cmap = plt.get_cmap("cividis"); COL = [cmap(x) for x in np.linspace(0.05, 0.92, 5)]; MK = ["v", "s", "o", "D", "^"]
S.style()
fig, axes = plt.subplots(2, 3, figsize=(S.DOUBLE, 4.2), layout="constrained", gridspec_kw={"height_ratios": [1.6, 1]})
summ = {}
for k, (m, lab) in enumerate(MODELS):
    v = d[m]; cells = v["cells_vot_by_f0"]
    assert len(cells) == 35 and sum(c["n"] for c in cells) == v["n_stimuli"] == 4573
    x = np.array([c["mean_sigmoid_L_forced"] for c in cells]); y = np.array([c["p_asp_free_given_lenis_aspirated"] for c in cells], float)
    n = np.array([c["n_lenis_aspirated"] for c in cells]); oth = np.array([c["other_rate"] for c in cells])
    S.describe(f"F12 {lab} free P(asp)", y); S.describe(f"F12 {lab} n L/A per cell", n); S.describe(f"F12 {lab} other rate", oth)
    ax = axes[0, k]
    ax.plot([0, 1], [0, 1], color=S.GREY, lw=0.6, ls=":")
    for i, f in enumerate(F0):
        sel = [j for j, c in enumerate(cells) if c["f0_st"] == f]
        ax.scatter(x[sel], y[sel], s=n[sel] / 3, color=COL[i], marker=MK[i], edgecolor="black", lw=0.3, label=f"{f:+g} st", zorder=3)
    r = v["pearson_r_cells_free_vs_forced"]
    ax.text(0.03, 0.97, f"r = {r:.2f} (35 cells)", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 0.6)
    ax.set_xlabel("Forced choice: mean P(aspirated)"); ax.set_title(lab, loc="left")
    if k == 0:
        ax.set_ylabel("Free transcription: share aspirated\n(of lenis/aspirated outputs)")
    ax.grid(color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    bx = axes[1, k]
    for i, f in enumerate(F0):
        sel = sorted([c for c in cells if c["f0_st"] == f], key=lambda c: c["vot_ms"])
        bx.plot([c["vot_ms"] for c in sel], [100 * c["other_rate"] for c in sel], color=COL[i], marker=MK[i], ms=2.8, lw=0.9)
    bx.set_ylim(0, max(30, 100 * oth.max() * 1.15)); bx.set_xlabel("VOT step (ms)")
    if k == 0:
        bx.set_ylabel("Other outputs (%)\n(other onset, deleted, fortis)")
    bx.grid(color="#eeeeee", lw=0.5); bx.set_axisbelow(True)
    summ[lab] = (float(y.min()), float(y.max()), r, v["free_cat_rates"]["aspirated"], v["free_cat_rates"]["lenis"])
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, title="F0 shift (marker area ∝ lenis/aspirated outputs in the cell)", loc="outside lower center", ncol=5, fontsize=7)
w = {lab: d[m]["w_F0_free_conditional_logit"] for m, lab in MODELS}
print("캡션 후보: Free transcriptions of the confirmation stimuli (4,573 per model): in each manipulation cell, the share of aspirated "
      "spellings among lenis/aspirated outputs (y) against the forced-choice P(aspirated) (x). " +
      "; ".join(f"{lab}: {100*a:.1f}% aspirated and {100*le:.1f}% lenis outputs overall, cell shares {100*lo:.0f}–{100*hi:.0f}%, r = {r:.2f}"
                 for lab, (lo, hi, r, a, le) in summ.items()) +
      ". Lower panels: share of other outputs per cell (descriptive). Item-level preferences, which this analysis does not separate from the cues, "
      "may also shape the free choice; secondary analysis with details fixed before the run.")
for lab, ww in w.items():
    print("  w_F0_free", lab, ww["point"], ww["ci95_item_bootstrap"], ww["n_items"], ww["n_boot_fail"])
S.save(fig, "v7_F12_free_vs_forced")
