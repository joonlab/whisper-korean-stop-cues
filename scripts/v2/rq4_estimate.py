#!/usr/bin/env python3
"""RQ4 계산 견적 1차 (turn 119). 연기 측정 파일(smoke_*.json·guard_smoke_*.json)만 읽어 시나리오별 총 시간을 낸다.
학습을 돌리지 않는다. 가정은 모두 출력 JSON 의 assumptions 에 적는다.
실행: /usr/bin/python3 scripts/v2/rq4_estimate.py  → results/v2/phase5_pilot/estimate_turn119.json
"""
import json, os, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(ROOT, "results", "v2", "phase5_pilot")
BUDGET_H = 72.0


def j(name):
    return json.load(open(os.path.join(P, name)))


def main():
    sm = j("smoke_b8gc.json")
    g = j("guard_smoke_b8gc.json")
    sec_per_utt = sm["sec_per_step"] / sm["batch"]
    dev_eval_sec = sm["dev_eval"]["wall_sec"]
    A = dict(
        config="batch 8 · gradient checkpointing · fp32 · 30 s 패딩 · AdamW (smoke_b8gc)",
        sec_per_utt_train=round(sec_per_utt, 4),
        dev_pass_sec=dev_eval_sec,
        dev_pass_note="dev 426 탐욕 디코딩 실측 벽시계. dev 손실(순전파만) 한 번은 이보다 짧으므로 상한으로 쓴다",
        eval_every_steps=100, per_run_fixed_sec=30 + dev_eval_sec,
        per_run_fixed_note="모델·자료 적재 30 s(추정) + 고른 체크포인트의 dev CER 디코딩 1회",
        margin=0.15, margin_note="열·메모리 단편화·체크포인트 저장(실측 1.9 s/회)·스파이크(40스텝 중 11.7 s 1회) 몫. 측정 아님, 가정",
        lr_candidates=[3e-6, 1e-5, 3e-5], lambda_candidates=[0.1, 0.3, 1.0],
        hp_runs_go_to="max-step 후보의 최댓값까지(상수 lr 이라 짧은 후보는 같은 궤적의 앞부분으로 정확히 재현)",
        reuse="std 1h s0 와 aux 1h s0(고른 λ) 본 실행은 탐색 실행을 재사용(2회 절약)",
        budget_h=BUDGET_H, budget_scope="탐색 + 본 실행 학습·dev 평가 합. MFA·F0 준비는 CPU 라 별도 표기",
    )

    def run_h(steps, beff):
        train = steps * beff * sec_per_utt
        ev = steps / A["eval_every_steps"] * dev_eval_sec
        return (train + ev + A["per_run_fixed_sec"]) * (1 + A["margin"]) / 3600

    sc = []
    for beff in (16, 8):
        smax = 2000
        hp_lr = 3 * run_h(smax, beff)
        for S in (500, 1000, 2000):
            r = run_h(S, beff)
            hp = hp_lr + 3 * r
            for sizes in (3, 2):
                for seeds in (3, 2):
                    n_main = 4 * sizes * seeds
                    tot = hp + (n_main - 2) * r
                    sc.append(dict(eff_batch=beff, max_steps=S, sizes=["1h", "10h", "full"][:sizes], seeds=seeds,
                                   n_runs_main=n_main, n_runs_hp=6, per_run_h=round(r, 2), hp_h=round(hp, 1),
                                   total_h=round(tot, 1), feasible=tot <= BUDGET_H))
    out = dict(assumptions=A, guard_b8gc=dict(wired_base_gb=g["wired_base_gb"], wired_peak_gb=g["wired_peak_gb"]),
               scenarios=sc, command="/usr/bin/python3 scripts/v2/rq4_estimate.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(out, open(os.path.join(P, "estimate_turn119.json"), "w"), ensure_ascii=False, indent=1)
    for s in sc:
        if s["seeds"] == 3 or len(s["sizes"]) == 2:
            print(s["eff_batch"], s["max_steps"], "+".join(s["sizes"]), "seeds", s["seeds"], "run", s["per_run_h"], "hp", s["hp_h"],
                  "total", s["total_h"], "OK" if s["feasible"] else "over")


if __name__ == "__main__":
    main()
