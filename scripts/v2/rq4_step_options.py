#!/usr/bin/env python3
"""V5 «최대 스텝을 크기에 어떻게 쓰나» 선택지 3개의 72 h 견적 (turn 121, D-V5-10 판단 자료).

입력: results/v2/phase5_pilot/diag_10h_curve.json(std 10h 시드 0 lr 3e-6, 진단 전용) · lr_search.json · lr*_curve.json(시간 실측)
      aux_labels_1h/align_cost.json(MFA 1h 실측)
안:
  (A) 사전등록 문언 그대로: 모든 크기 최대 250 스텝, 인내 2(간격 50).
  (B) amend: 크기별 최대 스텝 = 그 크기 std 시드 0 실행의 dev 손실 최저 스텝(그 std 실행은 V6 본 실행으로 재사용).
      1h 는 t121 선택(체크포인트 100), 10h 는 진단 곡선의 최저, full 은 모름 → 가정 3개(10h 와 같음·10h 의 2배·상한 2,000).
  (C) §6.7 분기 1: 크기 1h·10h 만, 확증 크기 10h. 10h 최대 스텝은 (B) 규칙.
시간 모형(실측 평균): 학습 sec/step, 50 스텝마다 dev 손실 평가, 고른 체크포인트 dev 디코딩 1회, 적재. 조기 종료는 넣지 않는다(보수적).
실행: /usr/bin/python3 scripts/v2/rq4_step_options.py → results/v2/phase5_pilot/step_options.json
"""
import json, os, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(ROOT, "results", "v2", "phase5_pilot")
BUDGET = 72.0
MARGIN = 0.15


def j(n):
    return json.load(open(os.path.join(P, n)))


def main():
    diag = j("diag_10h_curve.json")
    sel = j("lr_search.json")
    ev = {e["step"]: e for e in diag["evals"]}
    s_min = min(ev, key=lambda s: ev[s]["dev_loss"])
    dec = {s: e for s, e in ev.items() if e.get("dev_cer_all") is not None}
    # 10h 곡선에서: 손실 최저·250·1000 의 CER(디코딩한 지점만), 250 에서 자른 손실(pp)
    near = lambda s: min(dec, key=lambda d: (abs(d - s), d))  # noqa: E731
    d_min = near(s_min)
    diag_sum = dict(lr=diag["lr"], n_train_utts=diag["n_train_utts"], train_hours=diag["train_hours"],
                    loss_min_step=s_min, loss_min=ev[s_min]["dev_loss"],
                    cer_at_loss_min=dec.get(s_min, {}).get("dev_cer_all"), cer_nearest_decoded_step=d_min, cer_nearest=dec[d_min]["dev_cer_all"],
                    cer_250=dec.get(250, {}).get("dev_cer_all"), cer_1000=dec.get(1000, {}).get("dev_cer_all"),
                    cer_min_step=min(dec, key=lambda s: dec[s]["dev_cer_all"]), cer_min=min(e["dev_cer_all"] for e in dec.values()),
                    loss_250=ev.get(250, {}).get("dev_loss"), loss_min_at_last_eval=(s_min == max(ev)),
                    by_dataset={s: dict(zeroth=dec[s]["dev_cer_zeroth"], fleurs=dec[s]["dev_cer_fleurs"]) for s in sorted(dec)},
                    curve=[(s, ev[s]["dev_loss"], ev[s].get("dev_cer_all")) for s in sorted(ev)])
    c250 = diag_sum["cer_250"]
    how = "250 지점 디코딩값"
    if c250 is None and 200 in dec and 300 in dec:  # 250 은 디코딩하지 않았다(--decode-every 100) → 양옆 중 나쁜 쪽(보수적)
        c250 = max(dec[200]["dev_cer_all"], dec[300]["dev_cer_all"])
        how = "250 은 디코딩하지 않아 200·300 디코딩값 중 큰 쪽(보수적)"
    diag_sum["cer_200"], diag_sum["cer_300"] = dec.get(200, {}).get("dev_cer_all"), dec.get(300, {}).get("dev_cer_all")
    if c250 is not None:
        diag_sum["cer_loss_if_cut_at_250_pp"] = round(c250 - dec[d_min]["dev_cer_all"], 4)
        diag_sum["cer_loss_if_cut_at_250_vs_cer_min_pp"] = round(c250 - diag_sum["cer_min"], 4)
        diag_sum["cer_loss_if_cut_at_250_note"] = ("(250 지점 CER) − (손실 최저 체크포인트 CER). 양수면 250 에서 자르면 나빠진다. "
                                                   "§4 의 조기 종료는 손실 최저를 고르므로 이 값이 규칙상의 손실이다. 두 번째 값은 CER 최저 대비(규칙 밖, 참고). 250 값: " + how)
    # 시간 모형
    tim = [sel["runs"][lr]["timing"] for lr in ("1e-06", "3e-06") if "timing" in sel["runs"].get(lr, {})]
    tim.append(dict(sec_per_step_mean=sum(i["sec_per_step"] * i["n_steps"] for i in diag["intervals"]) / sum(i["n_steps"] for i in diag["intervals"]),
                    dev_loss_sec_mean=sum(e["dev_loss_sec"] for e in diag["evals"]) / len(diag["evals"]),
                    decode_sec_mean=sum(e.get("decode_sec") or 0 for e in diag["evals"] if e.get("decode_sec")) / max(1, len(dec))))
    sps = max(t["sec_per_step_mean"] for t in tim)
    loss_sec = max(t["dev_loss_sec_mean"] for t in tim)
    dec_sec = max(t["decode_sec_mean"] for t in tim)
    load = {"1h": 15, "10h": 60, "full": 180}

    def run_h(steps, size):
        return (steps * sps + steps / 50 * loss_sec + dec_sec + load[size]) * (1 + MARGIN) / 3600

    spent = dict(t120_search_h=11.1, t121_grid_h=round((j("guard_lr1e-06.json")["elapsed_sec"] + j("guard_lr3e-06_i50.json")["elapsed_sec"]) / 3600, 2),
                 t121_diag_10h_h=round((j("guard_diag_10h.json")["elapsed_sec"] + j("guard_diag_10h_attempt1_killed.json")["elapsed_sec"]) / 3600, 2),
                 t121_mfa_1h_h=round(j("aux_labels_1h/align_cost.json")["mfa_wall_sec"] / 3600, 3))
    spent_h = sum(spent.values())
    lam_h = 3 * run_h(250, "1h")  # λ 탐색: aux 1h 시드 0 × λ 3개, 최대 250(A·C) — B 는 1h 최대 스텝으로
    s1 = 200  # 1h: 체크포인트 100 + 인내 2(=100 스텝) → 200 에서 멈춤
    s10 = s_min + 100
    opts = {}
    # (A)
    a = sum(12 * run_h(250, sz) for sz in ("1h", "10h", "full"))
    opts["A"] = dict(desc="사전등록 문언 그대로: 모든 크기 최대 250 스텝(인내 2)", n_runs=36, main_h=round(a, 1), lambda_h=round(lam_h, 1),
                     spent_h=round(spent_h, 1), total_h=round(spent_h + lam_h + a, 1),
                     validity="확증 대비(같은 크기 안 K1·K2·K3)는 같은 계산량 비교라 타당. 다만 10h·full 의 std 기준선이 덜 학습된 상태일 수 있다(진단 참조)",
                     size_axis="«같은 계산량(4,000발화 통과)에서 자료 다양성의 차이». full 은 약 0.3 에폭만 본다")
    # (B)
    b_rows = {}
    for tag, sfull in (("full=10h", s10), ("full=2×10h", 2 * s_min + 100), ("full=2000", 2000)):
        tot = 12 * run_h(s1, "1h") + 12 * run_h(s10, "10h") + 12 * run_h(sfull, "full")
        b_rows[tag] = dict(max_steps={"1h": s1, "10h": s10, "full": sfull}, main_h=round(tot, 1),
                           total_h=round(spent_h + 3 * run_h(s1, "1h") + tot, 1))
    for r in b_rows.values():
        r["feasible"] = r["total_h"] <= BUDGET
    opts["B"] = dict(desc="amend: 크기별 최대 스텝 = 그 크기 std 시드 0 의 dev 손실 최저(+인내 100 스텝). std 시드 0 은 본 실행 재사용", n_runs=36,
                     scenarios=b_rows, spent_h=round(spent_h, 1),
                     validity="확증 대비 타당성은 A 와 같다(같은 크기 안). 최대 스텝을 std 곡선으로 정하므로 지식 조건에 유리·불리한 점은 없다(모든 조건 공통)",
                     size_axis="«각 크기에서 dev 손실이 바닥인 지점까지» — 크기 축이 «데이터를 더 주면»의 뜻에 가깝다. 계산량은 크기마다 다르다")
    c_main = 12 * run_h(s1, "1h") + 12 * run_h(s10, "10h")
    opts["C"] = dict(desc="§6.7 분기 1: 1h·10h 만, 확증 크기 10h, 10h 최대 스텝은 B 규칙", n_runs=24, max_steps={"1h": s1, "10h": s10},
                     main_h=round(c_main, 1), total_h=round(spent_h + 3 * run_h(s1, "1h") + c_main, 1),
                     validity="확증 대비는 10h 안에서 타당. full 을 빼는 이유가 «예산»이 아니라 «학습 길이»가 되므로 §6.7 문언(계산 예산으로 못 돌릴 때)과 맞는지 감독 판단 필요",
                     size_axis="1h 대 10h 두 점뿐. «개선폭 대 데이터 크기» 경향은 두 점으로만 기술")
    for k in ("A", "C"):
        opts[k]["feasible"] = opts[k]["total_h"] <= BUDGET
    out = dict(diag_10h=diag_sum, time_model=dict(sec_per_step=round(sps, 2), dev_loss_sec_per_eval=round(loss_sec, 1), decode_sec=round(dec_sec, 1),
                                                   eval_every=50, load_sec=load, margin=MARGIN, note="t121 실행 3개(1e-6·3e-6 i50·10h 진단) 실측 중 가장 느린 값"),
               spent=spent, options=opts, budget_h=BUDGET,
               note="10h 진단 실행은 하이퍼파라미터 선택에 쓰지 않고 본 실행으로 재사용하지 않는다(decisions D-V5-6~10). 조기 종료는 견적에 넣지 않았다(보수적)",
               command="/usr/bin/python3 scripts/v2/rq4_step_options.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(out, open(os.path.join(P, "step_options.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(diag={k: diag_sum[k] for k in ("loss_min_step", "loss_min", "cer_nearest_decoded_step", "cer_nearest", "cer_200", "cer_300",
                                                         "cer_min_step", "cer_min")} | {"cut250_pp": diag_sum.get("cer_loss_if_cut_at_250_pp")},
                          A=opts["A"]["total_h"], B={k: v["total_h"] for k, v in b_rows.items()}, C=opts["C"]["total_h"]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
