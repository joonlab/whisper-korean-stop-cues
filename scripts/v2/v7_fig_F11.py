#!/usr/bin/env python3
"""F11 오류 분류 교차표(부록). 출처 results/v2/stats/old_i_errtype.json(post_hoc) cross_kiwi_by_jamo5_C0_test.
칸 = 건수 + 행 비율(%), 위·오른쪽 가장자리 막대 = 열·행 합. 합 = Σ D1 assert.
레퍼런스: ref/viz_ref_20261127/02_재현/08_heatmap_marginals — 칸 평면 + 가장자리 합 막대, 가장자리 합 = 전체 assert.
색: 행 비율(0–100%, cividis 10단계, pcolormesh 벡터). 칸 크기는 범주 그대로(임의 구간화 없음)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm

d = json.load(open(os.path.join(S.ROOT, "results/v2/stats/old_i_errtype.json"), encoding="utf-8"))
X = d["cross_kiwi_by_jamo5_C0_test"]
ROWS = [("a_nonword", "(a) non-word"), ("b_realword", "(b) real-word"), ("c_particle", "(c) particle/ending"), ("d_spacing", "(d) spacing"),
        ("e_num_prop", "(e) number/proper noun"), ("f_insdel", "(f) insertion/deletion"), ("none", "outside regions")]
COLS = [("series", "series\n(lenis/asp./fortis)"), ("coda", "coda"), ("vowel", "vowel"), ("other_sub", "other\nsubstitution"),
        ("insdel_space", "insertion/\ndeletion/space")]
M = np.array([[X[r][c] for c, _ in COLS] for r, _ in ROWS], float)
assert M.sum() == d["sum_equals_D1_total"] == 18979
rt, ct = M.sum(1), M.sum(0)
assert rt.sum() == ct.sum() == M.sum()
P = np.divide(M, rt[:, None], out=np.zeros_like(M), where=rt[:, None] > 0) * 100
S.style()
fig = plt.figure(figsize=(S.DOUBLE, 3.1), layout="constrained")
gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.22], height_ratios=[0.22, 1])
ax = fig.add_subplot(gs[1, 0]); top = fig.add_subplot(gs[0, 0], sharex=ax); rig = fig.add_subplot(gs[1, 1], sharey=ax)
cmap = plt.get_cmap("cividis")
Pm = np.ma.masked_where(M == 0, P)                       # 0 건 칸은 비워 둔다(0% 와 구분)
im = ax.pcolormesh(np.arange(len(COLS) + 1) - 0.5, np.arange(len(ROWS) + 1) - 0.5, Pm, cmap=cmap,
                   norm=BoundaryNorm(np.linspace(0, 100, 11), cmap.N), edgecolors="white", linewidth=0.6)
for i in range(len(ROWS)):
    for j in range(len(COLS)):
        if M[i, j]:
            ax.text(j, i, f"{int(M[i, j]):,}\n{P[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if P[i, j] < 55 else "black")
ax.set_xticks(range(len(COLS)), [c for _, c in COLS], fontsize=7)
ax.set_yticks(range(len(ROWS)), [r for _, r in ROWS], fontsize=7); ax.set_ylim(len(ROWS) - 0.5, -0.5)
ax.set_xlabel("Jamo/surface class (this revision)"); ax.set_ylabel("Kiwi rule class (earlier analysis)")
for s in ax.spines.values():
    s.set_visible(False)
ax.text(1.5, 3, "blank = no edits", ha="center", va="center", fontsize=7, color=S.GREY)
top.bar(range(len(COLS)), ct, color=S.GREY); top.axis("off")
for j, v in enumerate(ct):
    top.text(j, v, f"{int(v):,}", ha="center", va="bottom", fontsize=7)
rig.barh(range(len(ROWS)), rt, color=S.GREY); rig.axis("off")
for i, v in enumerate(rt):
    rig.text(v, i, f" {int(v):,}", va="center", fontsize=7)
fig.colorbar(im, ax=[ax, rig], label="Row share (%)", shrink=0.8, pad=0.01)
S.describe("F11 cells", M.ravel())
ser = M[:, 0]
print(f"캡션 후보: Character edits of the uncorrected test transcripts (all four layers, {int(M.sum()):,} edits) cross-classified by the "
      f"Kiwi-based rule classes of the original manuscript (rows) and the jamo/surface classes used here (columns). Of the {int(ser.sum())} "
      f"series-class edits (same-series onset change, with or without a vowel change; broader than the 157 confusions in RQ1), {int(ser[1])} fell in the Kiwi «real-word» class and {int(ser[0])} in «non-word». "
      "Cell: count and row share. Analysis defined after the test results.")
S.save(fig, "v7_F11_errtype_cross")
