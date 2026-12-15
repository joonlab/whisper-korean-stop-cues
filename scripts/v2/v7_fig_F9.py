#!/usr/bin/env python3
"""F9 기제 곡선(부록). 출처 results/v2/finetune/runs/<aux|aux_shuf>__10h__s<k>/curve.json(aux_eval_step0 + evals[].aux_eval)
· explore_oldlr/aux__1h__s0/curve.json(옛 lr, 새 모듈 lr 없음, 확증에서 뺀 실행).
(a) 학습 자료 고정 64발화의 보조 헤드 CE(각 실행 자신의 학습 목표: aux 는 참 라벨, aux_shuf 는 섞은 라벨), 사전분포 CE 선, 스텝 100(확증
체크포인트, 24 실행 모두) 세로선. (b) aux 참 라벨 범주별 재현율.
레퍼런스: 표준 선 그림(갤러리 해당 없음). 시드 3개는 얇은 선, 평균은 굵은 선."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_figstyle as S
import matplotlib.pyplot as plt
import numpy as np

FT = os.path.join(S.ROOT, "results/v2/finetune")


def curve(p):
    d = json.load(open(p, encoding="utf-8"))
    st = [0] + [e["step"] for e in d["evals"]]
    ae = [d["aux_eval_step0"]] + [e["aux_eval"] for e in d["evals"]]
    return d, st, ae


S.style()
fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.3), layout="constrained")
PRI = {}
for cond, col, lab in (("aux", S.OI["orange"], "category head (true labels)"), ("aux_shuf", S.OI["green"], "shuffled-label head")):
    ys = []
    for k in range(3):
        d, st, ae = curve(os.path.join(FT, "runs", f"{cond}__10h__s{k}", "curve.json"))
        assert d["selected"]["step"] == 100
        y = [x["target"]["ce"] for x in ae]
        pr = ae[0]["target"]["prior_entropy_ce"]
        assert abs(PRI.setdefault(cond, pr) - pr) < 1e-9          # 같은 조건의 시드끼리는 같은 라벨 분포
        assert d["lr_new"] == 0.003
        a.plot(st, y, color=col, lw=0.6, alpha=0.6)
        ys.append(y)
    a.plot(st, np.mean(ys, 0), color=col, lw=1.6, marker="o", ms=3, label=lab + ", 10 h")
    a.axhline(PRI[cond], color=col, lw=0.8, ls=":")
    a.text(175 if cond == "aux" else 60, PRI[cond] + (0.02 if cond == "aux" else -0.07), f"prior CE {PRI[cond]:.2f}", ha="center",
           va="bottom" if cond == "aux" else "top", fontsize=7, color=col)
    S.describe(f"F9 {cond} CE", np.ravel(ys))
d, st, ae = curve(os.path.join(FT, "explore_oldlr", "aux__1h__s0", "curve.json"))
assert d.get("lr_new") is None
a.plot(st, [x["target"]["ce"] for x in ae], color=S.GREY, ls="--", lw=1, marker="x", ms=3, label="earlier setting (no separate head lr), 1 h")
a.axvline(100, color=S.OI["vermillion"], lw=0.8)
a.text(97, 1.0, "checkpoint used\nfor confirmation", fontsize=7, color=S.OI["vermillion"], va="top", ha="right")
a.set_xlabel("Training step"); a.set_ylabel("Auxiliary cross-entropy (64 training utt.)")
a.set_title("(a) Auxiliary loss fell below the class prior", loc="left")
a.legend(fontsize=7, loc="upper right")
CATC = {"lenis": (S.OI["blue"], "o"), "aspirated": (S.OI["vermillion"], "^"), "fortis": (S.OI["purple"], "s"), "none": (S.GREY, "D")}
for c, (col, mk) in CATC.items():
    ys = []
    for k in range(3):
        d, st, ae = curve(os.path.join(FT, "runs", f"aux__10h__s{k}", "curve.json"))
        ys.append([x["true_labels"]["recall"][c] for x in ae])
    b.plot(st, np.mean(ys, 0), color=col, marker=mk, ms=3, lw=1.2, label=c)
b.axvline(100, color=S.OI["vermillion"], lw=0.8)
b.set_ylim(0, 1.02); b.set_xlabel("Training step"); b.set_ylabel("Frame recall (true labels)")
b.set_title("(b) Category head, 10 h, seed mean", loc="left")
b.legend(fontsize=7, ncol=2, loc="lower right")
d0 = [json.load(open(os.path.join(FT, "runs", f"aux__10h__s{k}", "curve.json")))["evals"][1]["aux_eval"]["target"]["ce"] for k in range(3)]
print(f"캡션 후보: At the checkpoint used for confirmation (step 100, all 24 runs), the auxiliary head's cross-entropy on 64 fixed training "
      f"utterances was {np.mean(d0):.2f} against its class-prior baseline {PRI['aux']:.2f} (10 h, mean of 3 seeds), so the null result in Fig. F7 "
      f"is not explained by a head that failed to learn; the shuffled-label head stayed at its own prior ({PRI['aux_shuf']:.2f}). Dotted lines: "
      "class-prior cross-entropy of each label set; dashed: earlier setting without a separate learning rate for new modules (1 h, excluded from confirmation).")
S.save(fig, "v7_F9_mechanism_curves")
