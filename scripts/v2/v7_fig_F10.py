#!/usr/bin/env python3
"""F10 디코딩 설정 견고성(부록). 출처 results/v2/stats/old_g_decoding.json(post_hoc). 층별 C0(빈 점) → C2 g35fl(찬 점) 덤벨,
설정 3개(B_t0·D1·D2)를 층 안에 나란히. 오른쪽 주석: 그 층 C0 의 TH-tail 발화 수.
레퍼런스: ref/viz_ref_20261127/02_재현/05_dumbbell — 앞 값(빈 점)·뒤 값(찬 점)을 잇는 선이 교정 이득이다."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt

g = json.load(open(os.path.join(S.ROOT, "results/v2/stats/old_g_decoding.json"), encoding="utf-8"))
LAY = [("wl3_clean", "large-v3, clean"), ("wl3_noisy", "large-v3, babble"), ("wl3t_clean", "turbo, clean"), ("wl3t_noisy", "turbo, babble")]
SET = [("B_t0", "greedy, no fallback (original)", S.OI["black"], "o"), ("D1", "library default (fallback, prev. text)", S.OI["vermillion"], "s"),
       ("D2_a1_p400", "original + VAD trim", S.OI["blue"], "^")]
S.style()
fig, ax = plt.subplots(figsize=(S.DOUBLE, 2.6), layout="constrained")
vals = []
for j, (L, lab) in enumerate(LAY):
    for i, (s, slab, col, mk) in enumerate(SET):
        r = g["settings"][s]["per_layer"][L]
        y = j * 4 + i
        c0, c2 = 100 * r["cer_C0"], 100 * r["cer_C2"]
        assert abs((r["cer_C0"] - r["cer_C2"]) - r["gain"]) < 1e-12
        vals += [c0, c2]
        ax.plot([c0, c2], [y, y], color=col, lw=2, alpha=0.35)
        ax.scatter(c0, y, marker=mk, facecolor="white", edgecolor=col, s=22, lw=1, zorder=3)
        ax.scatter(c2, y, marker=mk, color=col, s=22, zorder=3, label=slab if j == 0 else None)
        ax.text(14.6, y, f"{r['th_tail_utts']}", va="center", fontsize=7, color=col)
ax.text(14.6, -1.2, "tail utt.", fontsize=7, color=S.GREY)
ax.set_yticks([j * 4 + 1 for j in range(4)], [l for _, l in LAY]); ax.set_ylim(15, -2)
ax.set_xlim(5, 15.6); ax.set_xlabel("CER (%), hollow = no correction, filled = full correction (cheaper corrector)")
ax.grid(axis="x", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=7)
S.describe("F10 CER (%)", vals)
d1, d2 = g["settings"]["D1"]["gain_minus_B_t0_gain"], g["settings"]["D2_a1_p400"]["gain_minus_B_t0_gain"]
l1 = g["settings"]["D1"]["by_layer"]["wl3_clean"]["gain_minus_B_t0_gain"]
print(f"캡션 후보: Re-decoding the test set with the library default (D1) or with a VAD trim chosen on development data (D2) changed the pooled gain "
      f"from full correction with gemini-3.5-flash-lite by amounts close to zero (no equivalence test; pooled difference from the original setting {100*d1['delta']:+.3f} pp "
      f"[{100*d1['ci95'][0]:+.3f}, {100*d1['ci95'][1]:+.3f}] and {100*d2['delta']:+.3f} pp [{100*d2['ci95'][0]:+.3f}, {100*d2['ci95'][1]:+.3f}]); "
      f"D1 raised the uncorrected CER on large-v3 clean through repetition across 30-s windows and the gain in that layer changed by {100*l1['delta']:+.3f} pp "
      f"[{100*l1['ci95'][0]:+.3f}, {100*l1['ci95'][1]:+.3f}]; the selected VAD setting trimmed little "
      "trailing silence. Numbers at the right: utterances with ≥ 4 trailing excess characters. Analysis defined after the test results.")
S.save(fig, "v7_F10_decoding_settings")
