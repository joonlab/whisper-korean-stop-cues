#!/usr/bin/env python3
"""F3 범주 경계, 모델 3. 위: VOT 단계 × F0 단계 칸의 항목 중심화 로그오즈 ΔL = L − (그 항목 자극 평균 L) 의 평균(nat).
   분석식(§6)이 항목 절편을 두고 단서 기울기를 보므로 같은 양을 그린다. 아래: §6 의 기술 정의대로 F0 단계별 평균 σ(L) 곡선.
   σ(L) 칸 평균이 0.13~0.37 이라 0~1 척도 히트맵에서는 차이가 안 보이고 50% 교차가 없다(아래 패널에 적음).
출처 results/v2/phase3/scores_<model>.csv(confirm, L) + stimuli_manifest.csv(목표 격자 target_vot_ms·target_f0_st, excluded=0).
레퍼런스: ref/viz_ref_20261127/02_재현/08_heatmap_marginals — 칸 평면 + 가장자리 요약, 가장자리 합=전체 assert 를
«칸마다 자극 수 합 = 전체 자극 수» assert 로 옮겼다. 칸 = 조작 격자 그대로(임의 구간화 없음, checklist §4 해당 없음).
색: cividis(순서형, 색맹 친화), 칸 안에 값 숫자를 같이 써서 색만으로 읽지 않게 했다."""
import csv, json, math, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np

P3 = os.path.join(S.ROOT, "results/v2/phase3")
man = {r["stim_id"]: r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))}
MODELS = [("whisper-small", "small"), ("whisper-large-v3", "large-v3"), ("whisper-large-v3-turbo", "large-v3-turbo")]
VOT = [25, 40, 50, 60, 75, 85, 100]; F0 = [-6.5, -3.25, 0.0, 3.25, 6.5]
S.style()
fig, axes = plt.subplots(2, 3, figsize=(S.DOUBLE, 3.9), layout="constrained", gridspec_kw={"height_ratios": [1.05, 1]})
cmap = plt.get_cmap("cividis")
F0COL = [cmap(x) for x in np.linspace(0.05, 0.92, len(F0))]
MK = ["v", "s", "o", "D", "^"]
EFF = {}
GRID = {}
DMAX = 5.0
for k, (m, lab) in enumerate(MODELS):
    rows = [r for r in csv.DictReader(open(os.path.join(P3, f"scores_{m}.csv"), encoding="utf-8")) if r["split"] == "confirm"]
    cell, celld = defaultdict(list), defaultdict(list)
    imean = defaultdict(list)
    for r in rows:
        imean[r["item_id"]].append(float(r["L"]))
    imean = {k: np.mean(v) for k, v in imean.items()}
    for r in rows:
        mm = man[r["stim_id"]]
        assert mm["excluded"] == "0" and mm["split"] == "confirm"
        key = (int(mm["target_vot_ms"]), float(mm["target_f0_st"]))
        cell[key].append(1 / (1 + math.exp(-float(r["L"]))))
        celld[key].append(float(r["L"]) - imean[r["item_id"]])
    assert sum(len(v) for v in cell.values()) == len(rows) == 4573, len(rows)
    G = np.array([[np.mean(cell[(v, f)]) for v in VOT] for f in F0])
    D = np.array([[np.mean(celld[(v, f)]) for v in VOT] for f in F0])
    f0_eff = D[F0.index(6.5), VOT.index(60)] - D[F0.index(-6.5), VOT.index(60)]
    vot_eff = D[F0.index(0.0), VOT.index(100)] - D[F0.index(0.0), VOT.index(25)]
    print(f"  {lab}: ΔL F0 −6.5→+6.5 st @60 ms = {f0_eff:.2f}, VOT 25→100 ms @0 st = {vot_eff:.2f}, max σ(L) cell = {G.max():.3f}")
    assert G.max() < 0.5
    EFF[lab] = (f0_eff, vot_eff)
    S.describe(f"F3 {lab} cell ΔL", D.ravel())
    N = np.array([[len(cell[(v, f)]) for v in VOT] for f in F0])
    GRID[m] = {"vot_ms": VOT, "f0_st": F0, "mean_delta_L_item_centred": D.round(6).tolist(), "mean_sigmoid_L": G.round(6).tolist(),
               "n_stimuli": N.tolist(), "n_stimuli_total": int(N.sum()), "n_items": len(imean),
               "f0_effect_nat_minus6p5_to_plus6p5_at_60ms": float(f0_eff), "vot_effect_nat_25_to_100ms_at_0st": float(vot_eff),
               "max_cell_mean_sigmoid_L": float(G.max())}
    S.describe(f"F3 {lab} cell mean P(asp)", G.ravel()); S.describe(f"F3 {lab} cell n", N.ravel())
    ax = axes[0, k]
    from matplotlib.colors import BoundaryNorm
    norm = BoundaryNorm(np.linspace(-DMAX, DMAX, 11), cmap.N)
    assert np.abs(D).max() <= DMAX, np.abs(D).max()
    im = ax.pcolormesh(np.arange(len(VOT) + 1) - 0.5, np.arange(len(F0) + 1) - 0.5, D, cmap=cmap, norm=norm,
                       edgecolors="white", linewidth=0.6)
    # turn 148: 칸 안 수치는 7 pt 에서 서로 겹쳐(칸 폭 < 글자 폭) 그리지 않는다. 값은 색막대로 읽고, 요약 효과는 원고 본문 매크로로 쓴다.
    ax.set_xticks(range(len(VOT)), VOT); ax.set_yticks(range(len(F0)), [f"{f:+g}" for f in F0])
    ax.set_title(lab, loc="left")
    ax.set_xlabel("VOT step (ms)")
    if k == 0:
        ax.set_ylabel("F0 shift (semitones)")
    for s in ax.spines.values():
        s.set_visible(False)
    bx = axes[1, k]
    for i, f in enumerate(F0):
        bx.plot(VOT, G[i], marker=MK[i], color=F0COL[i], ms=3.2, lw=1, label=f"{f:+g} st")
    bx.axhline(0.5, color=S.GREY, lw=0.6, ls=":")
    bx.set_ylim(0, 0.52); bx.set_xlabel("VOT step (ms)")
    bx.text(25, 0.485, "no cell reaches 0.5", fontsize=7, color=S.GREY, va="top")
    if k == 0:
        bx.set_ylabel("Mean P(aspirated)")
    bx.grid(color="#eeeeee", lw=0.5); bx.set_axisbelow(True)
cb = fig.colorbar(im, ax=axes[0, :], shrink=0.9, label="ΔL (nat, item-centred)", pad=0.01)
assert not cb.solids.get_rasterized()
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, title="F0 shift", loc="outside lower center", ncol=5, fontsize=7, handlelength=1.8)
for lab, (fe, ve) in EFF.items():
    assert fe > ve, lab
# rq3_fig_effects.json(reexpression, V8 매크로 원천) — 캡션 수치는 이 JSON 에서 다시 읽은 값과 같아야 한다
import v7_stats as St
St.save_json("rq3_fig_effects", {"source": "results/v2/phase3/scores_<model>.csv(confirm) + stimuli_manifest.csv(target_vot_ms·target_f0_st, excluded=0)",
                                 "definition": "ΔL = L − (그 항목 confirm 자극 평균 L), 칸 평균. 효과 = 칸 차(F0 +6.5 − −6.5 st @ VOT 60 ms; VOT 100 − 25 ms @ F0 0 st)",
                                 "models": GRID}, "reexpression",
             inputs=[os.path.join(P3, f"scores_{m}.csv") for m, _ in MODELS] + [os.path.join(P3, "stimuli_manifest.csv")])
_j = json.load(open(os.path.join(S.ROOT, "results/v2/stats/rq3_fig_effects.json"), encoding="utf-8"))["models"]
for m, lab in MODELS:
    assert abs(_j[m]["f0_effect_nat_minus6p5_to_plus6p5_at_60ms"] - EFF[lab][0]) < 1e-12 and abs(_j[m]["vot_effect_nat_25_to_100ms_at_0st"] - EFF[lab][1]) < 1e-12
print("캡션 후보: Across the manipulation grid, the −6.5→+6.5 st F0 shift raised Whisper's item-centred log-odds for the aspirated "
      "spelling more than the 25→100 ms VOT range (" + "; ".join(f"{l} {fe:.1f} vs {ve:.1f} nat" for l, (fe, ve) in EFF.items()) +
      "; confirm, 141 items, 4,573 stimuli per model; computed from results/v2/phase3/scores_<model>.csv). Lower panels: mean P(aspirated) stayed "
      "below 0.5 in every cell, consistent with a large lexical prior for the original spelling (item intercepts); the panels do not show that "
      "the model ignores aspiration, and they do not by themselves show which cue the model follows — the cue weights come from the slopes "
      "of the item-centred log-odds (Fig. F2).")
S.save(fig, "v7_F3_category_boundary")
