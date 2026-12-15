#!/usr/bin/env python3
"""F2 단서 비중(w_F0) 숲 그림. 출처 results/v2/phase3/cue_weights.json(사전학습 3모델, confirm 141항목) ·
results/v2/phase3/ft/rq3_ft_cue_weights.json(미세조정 조건×크기 시드 평균 + zeroshot small, confirm 41항목 zeroth_dev·fleurs_dev).
표본이 다르므로 두 패널로 나눈다(감독 걱정): (a) 141항목 · (b) 41항목. 같은 x축 범위·같은 0.5·0.862 선.
레퍼런스: 갤러리에 해당 형태 없음 — 계수 비교는 점+CI 숲 그림이 관례이고 0.5 기준선과의 위치를 바로 읽게 한다."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt

cw = json.load(open(os.path.join(S.ROOT, "results/v2/phase3/cue_weights.json"), encoding="utf-8"))
ft = json.load(open(os.path.join(S.ROOT, "results/v2/phase3/ft/rq3_ft_cue_weights.json"), encoding="utf-8"))
IDEAL = ft["ideal_observer_w_f0"]
assert abs(IDEAL - 0.862) < 1e-3
S.style()
fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.3), layout="constrained", sharex=True,
                           gridspec_kw={"width_ratios": [1, 1.25]})
vals = []
pre = [("whisper-small", "small"), ("whisper-large-v3", "large-v3"), ("whisper-large-v3-turbo", "large-v3-turbo")]
for y, (n, lab) in enumerate(pre):
    m = [x for x in cw["models"] if x["name"] == n][0]
    w, (lo, hi) = m["w_f0"], m["w_f0_ci"]
    vals += [w]
    a.errorbar(w, y, xerr=[[w - lo], [hi - w]], fmt="o", color=S.OI["black"], ms=4.5, elinewidth=0.9)
    a.text(hi + 0.008, y, f"{w:.2f}", va="center", fontsize=7, color=S.GREY)
a.set_yticks(range(3), [l for _, l in pre]); a.set_ylim(2.6, -0.6)
a.set_title(f"(a) Pretrained, {cw['models'][0]['n_items']} items", loc="left")
COND = [("zeroshot", "zero-shot small", S.OI["black"], "o"), ("std", "standard FT", S.OI["blue"], "o"),
        ("aux", "+ category head", S.OI["orange"], "s"), ("f0", "+ F0 adapter", S.OI["vermillion"], "^"),
        ("aux_shuf", "+ shuffled head", S.OI["green"], "D")]
rows = []
for cond, lab, col, mk in COND:
    for size in (["—"] if cond == "zeroshot" else ["1h", "10h"]):
        key = "zeroshot" if cond == "zeroshot" else f"{cond}@{size}"
        if cond == "zeroshot":
            m = [x for x in ft["models"] if x["name"] == "zeroshot" or x.get("condition") == "zeroshot"][0]
            w, (lo, hi) = m["w_f0"], m["w_f0_ci"]
        else:
            r = ft["conditions"][key]["w_f0_seed_mean"]; w, (lo, hi) = r["point"], r["ci"]
        rows.append((f"{lab}" + ("" if cond == "zeroshot" else f", {size}"), w, lo, hi, col, mk))
for y, (lab, w, lo, hi, col, mk) in enumerate(rows):
    vals.append(w)
    b.errorbar(w, y, xerr=[[w - lo], [hi - w]], fmt=mk, color=col, mfc=col if "10h" in lab or "zero" in lab else "white",
               ms=4.5, elinewidth=0.9)
b.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7); b.set_ylim(len(rows) - 0.4, -0.6)
b.set_title(f"(b) small, {ft['n_items']} items; open 1 h, filled 10 h", loc="left")
pass  # turn 148: 메모를 제목으로 옮겼다(점과 겹침)
for ax in (a, b):
    ax.axvline(0.5, color="black", lw=0.6, ls=":")
    ax.axvline(IDEAL, color=S.OI["purple"], lw=0.8, ls="--")
    ax.set_xlim(0.45, 0.9)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("F0 cue weight w(F0)")
a.text(0.505, 2.55, "equal\nweight", fontsize=7, ha="left", va="bottom", color=S.GREY)
a.text(IDEAL - 0.005, 2.55, "ideal\nobserver", fontsize=7, ha="right", va="bottom", color=S.OI["purple"])
S.describe("F2 w_F0", vals)
aux = ft["auxiliary_hypothesis_f0_vs_std"]
print("캡션 후보: All three pretrained models weighted F0 above VOT (w_F0 0.61–0.66, 141 items; Holm-corrected one-sided tests), "
      f"well below the ideal-observer value {IDEAL:.3f}; fine-tuning left w_F0 near 0.60 in every condition "
      f"(41 items; F0 adapter − standard at 10 h {aux['point']:+.3f} [{aux['ci'][0]:+.3f}, {aux['ci'][1]:+.3f}], seeds not resampled).")
S.save(fig, "v7_F2_cue_weights")
