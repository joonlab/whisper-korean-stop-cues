#!/usr/bin/env python3
"""V5 λ 선택 (turn 122). prereg/v2_phase4.md §4: λ∈{0.1, 0.3, 1.0} 를 aux 1h 시드 0 에서 dev CER 최저로, 동점(0.05 pp)이면 작은 λ.
고정(D-V5-3·6·10): lr 3e-6 · 최대 250 · 인내 2 · 평가 간격 50. 체크포인트 = 인내 규칙으로 멈춘 시점까지 dev 손실 최저(rq4_lr_select.simulate).
함께 보고: 보조 헤드가 배웠나(학습 보조 손실 구간 평균, 고정 64발화 보조 CE·범주별 재현율, 사전분포·균등 기준선), dev 데이터셋별 CER.
실행: .venv/bin/python scripts/v2/rq4_lambda_select.py → results/v2/phase5_pilot/lambda_search.json
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rq4_lr_select as LS  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "results", "v2", "phase5_pilot")
LAMS = ["0.1", "0.3", "1.0"]
S, PAT, TIE = 250, 2, 0.05


def main():
    std = json.load(open(os.path.join(P, "lr_search.json")))["selected"]
    out = dict(rule="§4 λ: aux 1h 시드 0, dev CER 최저, 동점 0.05 pp 면 작은 λ. 체크포인트는 최대 250·인내 2·간격 50 의 dev 손실 최저",
               fixed=dict(lr="3e-06", max_steps=S, patience=PAT, interval=LS.INTERVAL, micro_batch="4x4"),
               std_reference=dict(lr=std["lr"], chosen_step=std["chosen_step"], cer_all=std["cer_all"], cer_zeroth=std["cer_zeroth"], cer_fleurs=std["cer_fleurs"]),
               runs={}, command=".venv/bin/python scripts/v2/rq4_lambda_select.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    rows = []
    for lam in LAMS:
        f = os.path.join(P, f"lam{lam}_curve.json")
        if not os.path.isfile(f):
            out["runs"][lam] = dict(status="missing")
            continue
        c = json.load(open(f))
        g = json.load(open(os.path.join(P, f"guard_lam{lam}.json")))
        ev = {e["step"]: e for e in c["evals"]}
        r = LS.simulate(ev, S, PAT, "dev_cer_all")
        b = r["chosen_step"]
        a0 = c.get("aux_eval_step0", {})
        aux_curve = [dict(step=e["step"], dev_loss=e["dev_loss"], cer=e.get("dev_cer_all"),
                          aux_ce=e.get("aux_eval", {}).get("target", {}).get("ce"),
                          recall=e.get("aux_eval", {}).get("target", {}).get("recall"),
                          acc=e.get("aux_eval", {}).get("target", {}).get("acc")) for e in c["evals"]]
        last = c["evals"][-1].get("aux_eval", {}).get("target", {})
        info = dict(status=c["status"], chosen_step=b, stop_step=r["stop_step"], determined=r["determined"], dev_loss=r["dev_loss"],
                    cer_all=ev[b]["dev_cer_all"], cer_zeroth=ev[b]["dev_cer_zeroth"], cer_fleurs=ev[b]["dev_cer_fleurs"],
                    aux_learning=dict(
                        step0=a0.get("target"), at_chosen=ev[b].get("aux_eval", {}).get("target"), last=last,
                        train_aux_loss_by_interval=[(i["to_step"], i.get("train_aux_loss_mean")) for i in c["intervals"]],
                        ce_drop_step0_to_last=(round(a0["target"]["ce"] - last["ce"], 5) if a0 and last else None),
                        below_prior_entropy=(last.get("ce", 9) < last.get("prior_entropy_ce", 0)) if last else None,
                        note="ce 가 prior_entropy_ce(범주 비율만 맞히는 예측의 CE)보다 낮아야 «음향에서 범주를 배웠다»고 말할 수 있다"),
                    curve=aux_curve,
                    timing=dict(guard_rc=g["rc"], elapsed_h=round(g["elapsed_sec"] / 3600, 3), wired_base_gb=g["wired_base_gb"], wired_peak_gb=g["wired_peak_gb"],
                                sec_per_step_mean=round(sum(i["sec_per_step"] * i["n_steps"] for i in c["intervals"]) / sum(i["n_steps"] for i in c["intervals"]), 3)))
        out["runs"][lam] = info
        rows.append(dict(lam=lam, cer=info["cer_all"]))
    if rows:
        m = min(r["cer"] for r in rows)
        tied = sorted([r for r in rows if r["cer"] <= m + TIE], key=lambda r: float(r["lam"]))
        out["selected_lambda"] = tied[0]["lam"]
        out["tied"] = tied
        out["cer_spread_pp"] = round(max(r["cer"] for r in rows) - m, 4)
    if rows:
        lr = json.load(open(os.path.join(P, "lr_search.json")))
        std_c = json.load(open(os.path.join(P, LS.CURVE[lr["selected"]["lr"]])))
        std_hyp = next(e["dev_hyp"] for e in std_c["evals"] if e["step"] == lr["selected"]["chosen_step"])
        lc = json.load(open(os.path.join(P, f"lam{out['selected_lambda']}_curve.json")))
        lam_hyp = next(e["dev_hyp"] for e in lc["evals"] if e["step"] == out["runs"][out["selected_lambda"]]["chosen_step"])
        out["dev_ci_descriptive"] = dict(aux_selected_vs_std=LS.boot_diff(lam_hyp, std_hyp), aux_selected_vs_zeroshot=LS.boot_diff(lam_hyp, lr["zeroshot"]["hyp"]),
                                         label="dev 426, 시드 1개, 선택용 값 — 확증 아님")
    json.dump(out, open(os.path.join(P, "lambda_search.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out.get(k) for k in ("selected_lambda", "tied", "cer_spread_pp")}, ensure_ascii=False))
    for lam, r in out["runs"].items():
        if r.get("status") == "ok":
            al = r["aux_learning"]
            print(lam, r["chosen_step"], r["cer_all"], "aux ce", al["step0"]["ce"] if al["step0"] else None, "→", al["last"].get("ce"),
                  "prior", al["last"].get("prior_entropy_ce"), "recall", al["last"].get("recall"))


if __name__ == "__main__":
    main()
