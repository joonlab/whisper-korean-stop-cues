#!/usr/bin/env python3
"""F8 꼬리 환각 몫·30% 가드(부록). 감독 의견(turn 141): 계획 §4 «쌓기 차트 쓰지 않음» — 성분 3개와 순이득을 0 기준 나란한 막대로. 출처 results/v2/stats/old_e_tail_guard.json(post_hoc, AM-1 대상 판, 부록 B 분해).
(a)(b) 층별 폭포: C2(전체 교정) 이득 = 꼬리 삭제 + 대상 발화 나머지(음수면 본문 손상) + 대상 밖, 단위 CER pp(편집 ÷ 층 정답 글자 수).
(c) 가드를 뺀 CER − 가드 CER(280군집 CI), test C2·C6 과 dev C2.
레퍼런스: ref/viz_ref_20261127/03_확장실험/A_기사밖차트/07_waterfall — 분해 질문이라 폭포, 부분합 = 전체 assert(checklist §2).
wl3 clean 층을 진하게 강조한다(D-V7-17: 층별 서술)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt

e = json.load(open(os.path.join(S.ROOT, "results/v2/stats/old_e_tail_guard.json"), encoding="utf-8"))
M = json.load(open(os.path.join(S.ROOT, "results/metrics.json"), encoding="utf-8"))
NREF = {f"{r['engine']}_{r['noise']}": r["n_ref_chars"] for r in M if r["split"] == "test" and r["dataset"] == "ALL" and r["cond"] == "C0_raw"}
LAY = [("wl3_clean", "large-v3\nclean"), ("wl3_noisy", "large-v3\nbabble"), ("wl3t_clean", "turbo\nclean"), ("wl3t_noisy", "turbo\nbabble")]
PARTS = [("tail_deletion", "tail deleted", S.OI["vermillion"]), ("target_rest", "rest of tail utterances", S.OI["orange"]),
         ("outside_target", "other utterances", S.OI["skyblue"])]
S.style()
fig = plt.figure(figsize=(S.DOUBLE, 4.6), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1.9, 1])
share = {}
for k, (llm, name) in enumerate((("g38f", "gemini-3.8-flash"), ("g35fl", "gemini-3.5-flash-lite"))):
    ax = fig.add_subplot(gs[0, k])
    BARS = PARTS + [("G_edits", "net gain (sum)", "#4d4d4d")]
    for j, (L, lab) in enumerate(LAY):
        d = e["by_llm"][llm]["layers"][L]["C2_AM1"]
        n = NREF[L]
        assert abs(d["tail_deletion"] + d["target_rest"] + d["outside_target"] - d["G_edits"]) < 1e-9   # 부분합 = 순이득
        for i, (key, plab, col) in enumerate(BARS):        # 쌓지 않는다: 0 기준 짧은 가로 막대 4개를 나란히
            v = 100 * d[key] / n
            y = j + (i - 1.5) * 0.19
            ax.barh(y, v, height=0.17, color=col, edgecolor="black" if L == "wl3_clean" else "none", lw=0.6,
                    label=plab if j == 0 and k == 0 else None)
            if L == "wl3_clean":
                ax.text(max(v, 0) + 0.01, y, f"{d[key]:+.0f} edits", va="center", fontsize=7, color="black")
        share[(llm, L)] = d["tail_share_of_G"]
        G = 100 * d["G_edits"] / n
        if L != "wl3_clean":
            ax.text(G + 0.01, j + 1.5 * 0.19, f"tail {100 * d['tail_share_of_G']:.0f}%", va="center", fontsize=7, color=S.OI["vermillion"])
        else:
            ax.text(1.0, j - 0.5, f"tail = {d['tail_deletion']:.0f} of {d['G_edits']:.0f} net edits ({100 * d['tail_share_of_G']:.1f}%)",
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, fontweight="bold", color=S.OI["vermillion"])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(4), [l.replace("\n", ", ") for _, l in LAY]); ax.set_ylim(3.55, -0.75)
    ax.axhspan(-0.48, 0.48, color="#f2f2f2", zorder=0)
    xmax = max(100 * e["by_llm"][llm]["layers"][L]["C2_AM1"][q] / NREF[L] for L, _ in LAY for q in ("G_edits", "outside_target"))
    ax.set_xlim(-0.12, xmax * 1.3)
    ax.set_xlabel("CER reduction by full correction (pp)")
    ax.set_title(f"({'ab'[k]}) {name}", loc="left")
    if k == 1:
        ax.tick_params(labelleft=False)
    S.describe(f"F8 {llm} parts (pp)", [100 * e["by_llm"][llm]["layers"][L]["C2_AM1"][p] / NREF[L] for L, _ in LAY for p, _, _ in PARTS])
ax = fig.add_subplot(gs[1, :])
rows = []
for llm, mk in (("g38f", "o"), ("g35fl", "^")):
    for key, lab in (("test/C2_llm_all", "test, full correction"), ("test/C6_route_ling_jev", "test, rules + judge"), ("dev/C2_llm_all", "dev, full correction")):
        g = e["guard"][llm][key]
        rows.append((f"{'3.8-flash' if llm == 'g38f' else '3.5-flash-lite'}: {lab}", 100 * g["noguard_minus_guard"]["delta"],
                     [100 * x for x in g["noguard_minus_guard"]["ci95"]], mk, g["n_guard_rejected"]))
for y, (lab, v, (lo, hi), mk, nr) in enumerate(rows):
    ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=mk, color=S.OI["blue"], ms=4, elinewidth=0.9)
    ax.text(0.42, y, f"{nr} outputs rejected", va="center", fontsize=7, color=S.GREY)
ax.axvline(0, color="black", lw=0.6)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7); ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlim(-0.3, 0.6); ax.set_xlabel("CER without the guard − with the guard (pp), 95% CI over 280 clusters")
ax.set_title("(c) 30% edit-distance guard", loc="left")
fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=7)
assert all(abs(r[1]) < 0.1 for r in rows) and all(5 <= r[4] <= 15 for r in rows if "test" in r[0])
print(f"캡션 후보: Decomposition of the CER reduction from full correction (test, n = 839 per layer, AM-1 tail utterances). Pooled over "
      f"layers the deleted tails were {100*e['by_llm']['g38f']['pooled']['C2_AM1']['tail_share_of_G']:.1f}% (gemini-3.8-flash) and "
      f"{100*e['by_llm']['g35fl']['pooled']['C2_AM1']['tail_share_of_G']:.1f}% (gemini-3.5-flash-lite) of the gain, but in the large-v3 clean layer, "
      f"where tail hallucinations concentrate, they were {100*share[('g38f','wl3_clean')]:.0f}% and {100*share[('g35fl','wl3_clean')]:.0f}% "
      f"(tail {e['by_llm']['g38f']['layers']['wl3_clean']['C2_AM1']['tail_deletion']:.0f} of {e['by_llm']['g38f']['layers']['wl3_clean']['C2_AM1']['G_edits']:.0f} and "
      f"{e['by_llm']['g35fl']['layers']['wl3_clean']['C2_AM1']['tail_deletion']:.0f} of {e['by_llm']['g35fl']['layers']['wl3_clean']['C2_AM1']['G_edits']:.0f} net edits; the cheaper corrector damaged the rest of those utterances). "
      f"(c) Removing the 30% edit-distance guard changed CER by less than 0.1 pp in every condition as point estimates, with upper 95% limits up to "
      f"{max(r[2][1] for r in rows):+.2f} pp (5–15 rejected outputs per test condition). Analysis defined after the test results.")
S.save(fig, "v7_F8_tail_guard")
