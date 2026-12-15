#!/usr/bin/env python3
"""V5 pilot.json (turn 122). 판정기 check_v2 V5 키: model, steps, sec_per_step, wired_peak_gb, projected_hours_total,
n_runs_planned, feasible, plan. 모든 값은 results/v2/phase5_pilot/ 의 실측 파일에서 읽는다.

feasible 기준
  원 기준(PLAYBOOK_V2 V5, 세팅 세션 제안 — 감독이 데이터로 조정 가능): 가드 kill 없음 · wired 최대 < 24 GB · 견적 ≤ 72 h.
  새 기준(D-V5-14, 원 기준 판정 false 를 본 뒤 감독이 바꿈): 본 설정 가드 kill 0 · 본 설정 wired 증가분 최대 ≤ 15 GB · V6 시작 규칙(D-V5-15) 있음 · 견적 ≤ 72 h.
  `feasible` 키 = 새 기준. 원 기준 판정은 feasible_original 에 그대로 둔다.
  - «가드 kill 없음»은 본 설정(b4×4, empty_cache, dev 배치 8 — D-V5-11) 실행만으로 본다. 이전 설정의 kill 은 따로 적는다.
  - «wired 최대»는 guard 파일의 시스템 전체 wired 최대(문언 그대로). 프로세스 증가분(최대 − 시작값)도 같이 적는다.
  - 기준 하나라도 거짓이면 feasible=false 로 적는다(문언 그대로). 감독이 기준을 바꾸면 다시 돌린다.
실행: /usr/bin/python3 scripts/v2/rq4_pilot.py
"""
import glob, json, os, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(ROOT, "results", "v2", "phase5_pilot")
BUDGET, MARGIN, WIRED_MAX = 72.0, 0.15, 24.0
# 본 설정(b4×4)으로 돈 실행의 guard 파일과 곡선
MAIN = {"guard_lam0.1.json": "lam0.1_curve.json", "guard_lam0.3.json": "lam0.3_curve.json", "guard_lam1.0.json": "lam1.0_curve.json",
        "guard_diag_10h.json": "diag_10h_curve.json", "guard_smoke_f0.json": "smoke_f0.json", "guard_smoke_auxshuf.json": "smoke_auxshuf.json"}


def j(n):
    return json.load(open(os.path.join(P, n)))


def main():
    guards = {}
    for g in sorted(glob.glob(os.path.join(P, "guard*.json"))):
        d = json.load(open(g))
        guards[os.path.basename(g)] = dict(rc=d["rc"], base=d["wired_base_gb"], peak=d["wired_peak_gb"], inc=round(d["wired_peak_gb"] - d["wired_base_gb"], 2),
                                           elapsed_h=round(d["elapsed_sec"] / 3600, 3), killed=d.get("killed_reason"))
    killed = {k: v for k, v in guards.items() if v["rc"] == 99}
    ok = {k: v for k, v in guards.items() if v["rc"] != 99}
    main_g = {k: guards[k] for k in MAIN if k in guards}
    # sec/step (본 설정, 학습 스텝 가중 평균)
    steps = secs = 0.0
    for gk, ck in MAIN.items():
        if not os.path.isfile(os.path.join(P, ck)):
            continue
        for i in j(ck)["intervals"]:
            steps += i["n_steps"]
            secs += i["sec_per_step"] * i["n_steps"]
    sps = secs / steps
    lam = j("lambda_search.json")
    lr = j("lr_search.json")
    loss_sec = max(e["dev_loss_sec"] for ck in MAIN.values() if os.path.isfile(os.path.join(P, ck)) for e in j(ck)["evals"])
    dec_sec = max(e["decode_sec"] for ck in MAIN.values() if os.path.isfile(os.path.join(P, ck)) for e in j(ck)["evals"] if e.get("decode_sec"))
    load = {"1h": 15, "10h": 60, "full": 180}
    test_utts = 2 * 839  # clean·noisy
    test_dec = dec_sec * test_utts / 426

    # 조건별 sec/step(검토 지적 14): 본 설정 실측. aux_shuf 는 250 스텝 실측이 없어 aux(λ 선택값)와 같다고 둔다(보수적)
    def mean_sps(ck):
        iv = j(ck)["intervals"]
        return sum(i["sec_per_step"] * i["n_steps"] for i in iv) / sum(i["n_steps"] for i in iv)
    lam_sel = lam["selected_lambda"]
    sps_c = dict(std=mean_sps("diag_10h_curve.json"), aux=mean_sps(f"lam{lam_sel}_curve.json"), f0=mean_sps("smoke_f0.json"))
    sps_c["aux_shuf"] = max(sps_c["aux"], mean_sps("smoke_auxshuf.json"))
    COND = ("std", "aux", "f0", "aux_shuf")

    def run_h(size, cond, s=250):
        return (s * sps_c[cond] + s / 50 * loss_sec + dec_sec + test_dec + load[size]) * (1 + MARGIN) / 3600

    f0c = j("f0_cost.json") if os.path.isfile(os.path.join(P, "f0_cost.json")) else None
    mfa = j("aux_labels_full/align_cost.json") if os.path.isfile(os.path.join(P, "aux_labels_full/align_cost.json")) else None
    zs_test = test_dec * (1 + MARGIN) / 3600
    # D-V5-4: 72 h 예산에 탐색 시간을 넣는다 → V5 에 이미 쓴 MPS 시간(guard 전부의 벽시계 합)을 더한다(검토 지적 1)
    spent_v5 = sum(v["elapsed_h"] for v in guards.values())

    def scenario(sizes, seeds):
        n = len(COND) * len(sizes) * seeds
        train = sum(seeds * run_h(sz, c) for sz in sizes for c in COND)
        n_confirm = len(COND) * seeds  # amend_4 §2.2(검토 지적 8 반영): 2차 디코딩은 확증 크기 실행만
        second = n_confirm * test_dec * (1 + MARGIN) / 3600
        v6 = train + zs_test + second
        return dict(sizes=list(sizes), seeds=seeds, n_runs=n, confirm_size=sizes[-1], n_second_decode_runs=n_confirm,
                    v6_train_and_test_h=round(train, 1), second_decode_h=round(second, 1),
                    zeroshot_test_h=round(zs_test, 2), v6_total_h=round(v6, 1), v5_spent_h=round(spent_v5, 1),
                    total_with_v5_h=round(v6 + spent_v5, 1), within_72h=(v6 + spent_v5) <= BUDGET)
    # §6.7 분기 순서(decisions V0-1 (a): full 을 먼저 뺀다 → 그다음 시드 2)
    scen = [("full_3seeds", scenario(("1h", "10h", "full"), 3)), ("no_full_3seeds", scenario(("1h", "10h"), 3)),
            ("no_full_2seeds", scenario(("1h", "10h"), 2))]
    chosen_name, chosen = next(((k, v) for k, v in scen if v["within_72h"]), (None, None))
    proj = chosen["total_with_v5_h"] if chosen else scen[-1][1]["total_with_v5_h"]
    runs = {sz: sum(3 * run_h(sz, c) for c in COND) for sz in ("1h", "10h", "full")}
    second_dec = (chosen or scen[0][1])["second_decode_h"]
    wired_main = max(v["peak"] for v in main_g.values())
    crit = dict(
        no_guard_kill_main_setting=dict(value=all(v["rc"] != 99 for v in main_g.values()), runs=list(main_g)),
        wired_peak_lt_24gb=dict(value=wired_main < WIRED_MAX, wired_peak_main_gb=wired_main,
                                note="시스템 전체 wired(guard_run.py 가 vm_stat «Pages wired down» 을 읽음). 시작값이 다른 세션 작업에 따라 10.3~15.3 GB 로 바뀌었다"),
        projected_le_72h=dict(value=proj <= BUDGET, projected_hours_total=round(proj, 1),
                              scenario=chosen_name, definition="D-V5-4: V5 에 이미 쓴 MPS 시간 + 남은 V6(학습·dev 평가·test 디코딩 확증+2차). CPU 작업(MFA·F0·RQ3 CPU 채점)은 따로"))
    feasible_original = all(c["value"] for c in crit.values())
    inc_max = max(v["inc"] for v in main_g.values())
    crit_new = dict(
        no_guard_kill_main_setting=crit["no_guard_kill_main_setting"],
        wired_increment_max_le_15gb=dict(value=inc_max <= 15.0, increment_max_gb=inc_max,
                                         increments_gb={k: v["inc"] for k, v in main_g.items()}),
        start_rule_in_place=dict(value=os.path.isfile(os.path.join(ROOT, "scripts", "v2", "rq4_v6_run.py")),
                                 rule="D-V5-15·19·20: 시스템 wired ≤ 13 GB 이고 이 연구의 다른 MPS 실행(rq4_train.py·phase3_score.py --backend mps)이 없을 때만 시작. 60 s 간격, 대기 상한 6 h, 넘으면 시작하지 않고 blocked_wired/blocked_samerun·rc=3(강제 시작 없음). rc=99 면 b2×8 로 한 번",
                                 code="scripts/v2/rq4_v6_run.py", test="results/v2/phase5_pilot/v6_launch_test/launch_dryrun_{blocked,samerun,ok,retry}.json"),
        projected_le_72h=crit["projected_le_72h"])
    feasible = all(c["value"] for c in crit_new.values())
    proposal = dict(
        criterion="본 설정 실행의 wired 증가분(최대 − 시작값) ≤ 15 GB, 그리고 가드(28 GB) kill 없음",
        evidence=dict(increments_gb={k: v["inc"] for k, v in main_g.items()}, increment_max_gb=inc_max,
                      base_range_gb=[min(v["base"] for v in main_g.values()), max(v["base"] for v in main_g.values())]),
        reason="24 GB 는 시스템 전체 값이라 다른 세션이 올린 시작값(10.3~15.3 GB)에 좌우된다. 우리 프로세스가 더하는 양은 증가분이다. "
               "가드가 28 GB 에서 실제로 막아 주므로, 증가분 상한과 가드 무사고를 기준으로 삼으면 «이 학습이 안전한가»를 직접 잰다",
        feasible_under_proposal=(inc_max <= 15.0 and crit["no_guard_kill_main_setting"]["value"] and crit["projected_le_72h"]["value"]))
    std_sel = lr["selected"]
    plan = dict(
        lr=3e-6, max_steps=250, patience=2, eval_every=50, warmup=50, schedule="선형 워밍업 50 뒤 상수", eff_batch=16, micro_batch="4x4",
        grad_ckpt=True, precision="fp32", dev_batch=8, empty_cache="매 스텝·평가 앞뒤",
        lambda_aux=float(lam["selected_lambda"]),
        **({} if not os.path.isfile(os.path.join(P, "newlr_select.json")) else dict(
            lr_new_aux=j("newlr_select.json")["selected"]["aux"]["lr_new"],
            lr_new_f0=j("newlr_select.json")["selected"]["f0"]["lr_new"],
            lr_new_aux_shuf=j("newlr_select.json")["selected"]["aux_shuf"]["lr_new"],
            lr_new_source="results/v2/phase5_pilot/newlr_select.json (prereg/v2_amend_5.md §1.2, 격자 {3e-5, 3e-4, 3e-3}, 1h 시드 0)",
            lr_new_note="aux·f0 모두 기제 조건을 통과한 값이 격자 끝(3e-3) 하나뿐이었다. 격자는 넓히지 않는다(§1.2). std 에는 새 모듈이 없어 해당 없음",
            clip_rule="묶음마다 기울기 노름 1.0(백본·새 모듈 따로, D-V6-23)")),
        hp_evidence=dict(lr=dict(file="results/v2/phase5_pilot/lr_search.json", chosen_step=std_sel["chosen_step"], dev_cer=std_sel["cer_all"],
                                 rule="§4: std 1h 시드 0, dev 손실 최저 체크포인트의 dev CER 최저, 동점 0.05 pp 면 작은 값(D-V5-3·6)"),
                         lam=dict(file="results/v2/phase5_pilot/lambda_search.json", cer={k: v.get("cer_all") for k, v in lam["runs"].items()},
                                  chosen_step={k: v.get("chosen_step") for k, v in lam["runs"].items()})),
        conditions=["std", "aux", "f0", "aux_shuf"], zeroshot="학습 없음. runs/ 에 두지 않고 results/v2/finetune/zeroshot/ 에 디코딩만(n_runs_planned 에 넣지 않음)",
        sizes=chosen["sizes"], confirm_size=("full (§6.7 기본, 축소 없음)" if "full" in chosen["sizes"] else "10h (§6.7 분기 1: full 은 예산 72 h 안에 들지 않음 — D-V5-4 정의로 V5 사용 시간 포함)"),
        seeds=list(range(chosen["seeds"])), n_runs=chosen["n_runs"], scenarios=dict(scen), scenario_chosen=chosen_name, run_dir="results/v2/finetune/runs/<condition>__<size>__s<seed>/",
        aux_labels=dict(dir="data/cache/v2_rq4_aux/<size>/labels", perm="results/v2/phase5_pilot/aux_labels_<size>/aux_shuf_perm.json",
                        note="10h·full 라벨은 full 정렬에서, 1h 는 1h 정렬(λ 탐색과 같은 것). 두 1h 판의 일치율은 aux_labels_1h_fromfull/labels_compare.json"),
        order=["V6 첫 할 일: V4 인계 3·4항 — phase3_score.py 체크포인트 입력(models_ft.json 경로·sha256 고정)과 미세조정용 RQ3 분석(시드 평균·항목 부트스트랩) 스크립트를 채점 전에 커밋",
               "V6 둘째 할 일: 1h 체크포인트 하나로 RQ3 채점 시간(CPU, amend_1 §3 백엔드)을 재고, 채점 대상 수(확증 크기 체크포인트 × 시드)와 곱해 pilot.json 을 다시 판정(rq4_pilot.py). CPU 채점은 72 h MPS 예산 밖이지만 일정에는 넣는다(검토 지적 6)",
               "학습(rq4_v6_run.py → rq4_train.py --patience 2 --run-to-max --last-no-opt, 간격 50): " + " → ".join(f"{sz}({4 * chosen['seeds']})" for sz in chosen["sizes"]) + f", 크기 안에서는 std·aux·f0·aux_shuf × 시드 0~{chosen['seeds'] - 1}",
               "실행마다 dev_check.json(제외 규칙: NaN·inf 또는 dev CER > zeroshot + 5 pp = 14.6337%)을 커밋. 빠진 시드는 +10 으로 한 번",
               "모든 실행의 학습·dev 점검이 끝난 뒤에만 test 디코딩: zeroshot → 확증 체크포인트(hyp/) → 마지막 체크포인트(hyp_last/, amend_4)"],
        reduction_rule=("V6 도중: 마지막 크기 블록 시작 직전, (V5 사용 + 지금까지 V6 + 남은 학습 예상 + test 디코딩 전부) > 72 h 면 §6.7 다음 분기(시드 2)로 내린다. "
                        "계산 시간만 쓴다. test 디코딩은 학습이 모두 끝난 뒤라 이 판단 때 test 전사는 없다"),
        exclusion_threshold_dev_cer=14.6337,
        start_rule=dict(code="scripts/v2/rq4_v6_run.py", wired_max_gb=13.0, interval_sec=60, max_wait_sec=21600,
                        same_research_mps="이 연구 루트의 rq4_train.py 또는 phase3_score.py --backend mps 프로세스가 있으면 기다린다(D-V5-20)",
                        on_timeout="시작하지 않음: launch.json start_reason=blocked_wired|blocked_samerun, 래퍼 rc=3, V6 감독이 판단(D-V5-19). 강제 시작 없음",
                        wait_accounting="대기 시간은 launch.json waited_sec, V6 벽시계 보고에 넣고 학습 GPU 시간에는 넣지 않는다",
                        retry="rc=99 면 같은 설정 재시도 금지, b2×8(유효 16)로 한 번. b2×8 은 아직 한 번도 돌려 보지 않았다"),
        disk_rule="D-V5-21: ckpt/ 의 V5 체크포인트(48 GB)는 옮기거나 지우지 않는다. 데이터 볼륨 여유 < 20 GiB 가 되면 V6 감독이 박준 결정으로 올린다",
        confirm_size_decision="D-V5-18: 확증 크기 10h 수용(§6.7 분기 1, D-V5-4 예산 정의 그대로). 원고 문장: «계산 예산(탐색 포함 72 h) 때문에 확증 크기를 10h 로 줄였다(사전 규칙 §6.7)»",
        secondary_analysis=dict(prereg="prereg/v2_amend_4.md", what="확증 크기 실행의 마지막 체크포인트(스텝 250)로도 test 디코딩, 검정군 밖 기술(판정어 없음, 확증 크기·층 합산·K1~K3 6개만)",
                                mechanism_check="aux·aux_shuf 고른 체크포인트의 고정 64 학습 발화 보조 CE·범주별 재현율·사전분포 기준선 대비"),
        aux_label_source="1h = 1h 정렬, 10h·full = full 정렬(D-V5-17)",
        dev_values_label="이 V5 의 dev CER 차이는 모두 dev 426·시드 1개·선택용 값이다. 확증 아님(군집 부트스트랩 CI 는 lr_search.json·lambda_search.json dev_ci_descriptive)",
        decided_by=["D-V5-1~21 (reports/decisions.md)"])
    # turn 125: V6 RQ3 CPU 채점 시간 실측(rq3_timing_test/rq3_timing.json). D-V5-4 정의로 72 h MPS 예산 밖 — 판정은 그대로 두고 벽시계 판을 병기
    rq3t = j("rq3_timing_test/rq3_timing.json") if os.path.isfile(os.path.join(P, "rq3_timing_test", "rq3_timing.json")) else None
    rq3_block = None
    if rq3t:
        cpu_h = rq3t["projection"]["cpu_h_total"]
        test_mps_h = j("rq3_timing_test/guard_conc_train.json")["elapsed_sec"] / 3600
        rq3_block = dict(measured_file="results/v2/phase5_pilot/rq3_timing_test/rq3_timing.json", cpu_h_confirm_size=cpu_h,
                         sec_per_stimulus_alone=rq3t["alone"]["sec_per_stimulus"], n_checkpoints=rq3t["projection"]["n_checkpoints"],
                         train_slowdown_if_concurrent_pct=rq3t["train_test"]["slowdown_pct"], schedule="학습과 겹치지 않음(학습 끝난 뒤 순서대로)",
                         v6_test_mps_h=round(test_mps_h, 3),
                         judgement_d_v5_4=dict(projected_hours_total=round(proj, 1), within_72h=proj <= BUDGET,
                                               note="D-V5-4: CPU 채점은 72 h 예산 밖 — 판정 불변"),
                         judgement_if_cpu_and_test_mps_counted=dict(total_h=round(proj + cpu_h + test_mps_h, 1), within_72h=(proj + cpu_h + test_mps_h) <= BUDGET,
                                                                    note="참고: CPU 채점과 이 턴 시험 MPS 시간까지 72 h 에 넣은 벽시계 판"))
    out = dict(model="openai/whisper-small", revision="973afd24965f72e36ca33b3055d56a652f456b4d", steps=250, sec_per_step=round(sps, 3),
               sec_per_step_note="본 설정(b4×4) 실행 6개(λ 3·10h 진단·f0·aux_shuf 연기)의 학습 스텝 가중 평균. 견적은 조건별 값(sec_per_step_by_condition)으로 냈다",
               sec_per_step_by_condition={k: round(v, 3) for k, v in sps_c.items()},
               wired_peak_gb=wired_main, wired_peak_note="본 설정 실행의 시스템 전체 wired 최대. kill 된 이전 설정 실행은 wired_killed_runs",
               wired_all_ok_runs_max_gb=max(v["peak"] for v in ok.values()), wired_killed_runs=killed, guards=guards,
               projected_hours_total=round(proj, 1),
               projection=dict(per_run_h={sz: {c: round(run_h(sz, c), 3) for c in COND} for sz in load}, runs_h_3seeds={k: round(v, 1) for k, v in runs.items()},
                               scenarios=dict(scen), scenario_chosen=chosen_name, v5_spent_mps_h=round(spent_v5, 2),
                               zeroshot_test_h=round(zs_test, 2), second_decode_last_ckpt_h=round(second_dec, 1), dev_loss_sec=loss_sec, dev_decode_sec=dec_sec, test_decode_sec_per_run=round(test_dec, 1),
                               load_sec=load, margin=MARGIN,
                               prep_done=dict(mfa_full=mfa and dict(wall_sec=mfa["mfa_wall_sec"], cpu_sec=mfa["mfa_cpu_sec"]),
                                              f0_full=f0c and f0c["train_pool"]),
                               excluded=["V6 의 RQ3 CPU 채점 시간 — turn 125 실측(rq3_ft_scoring), D-V5-4 로 72 h 밖",
                                         "D-V5-15·19 시작 대기: 실행마다 0~6 h(벽시계, 학습 GPU 시간 아님 — D-V5-19). 기대값은 재지 않았다. V5 guard 중 시작값 13 GB 초과는 10h 진단(15.32 GB)과 겹쳐 띄운 시험(17.6 GB)이었다",
                                         "rc=99 재시도(b2×8) 시간: 한 번도 재지 않음. 발생 수 × 실행 시간 이상",
                                         "kill 된 실행이 kill 전까지 쓴 시간(V5 실측 0.4~0.69 h/회)",
                                         "시드 +10 재실행(제외 규칙 발동 시, 회당 실행 1회분)",
                                         "noisy test 디코딩: clean dev 디코딩 속도로 외삽했다(noisy 는 더 길 수 있다)",
                                         "CPU 작업(MFA·F0 준비는 이미 끝남, RQ3 CPU 채점)은 72 h MPS 예산 밖으로 따로 센다(D-V5-4 정의, turn 123 명시)",
                                         "조기 종료로 줄어드는 시간(보수적으로 250 스텝 전부를 셌다 — --run-to-max 라 실제로도 250 전부)"],
                               note="projected_hours_total = V5 에 이미 쓴 MPS 시간(guard 전부 합) + 고른 시나리오의 남은 V6. D-V5-4(탐색 시간 포함). turn 122 의 «남은 V6 만»(57.8 h) 정의는 D-V5-4 와 달라 맥락 없는 검토 지적 1 로 고쳤다. aux·aux_shuf 의 aux_eval(64발화 × 평가마다) 시간은 dev 평가 시간 실측에 들어 있다"),
               n_runs_planned=chosen["n_runs"], n_runs_note=f"4 조건(std·aux·f0·aux_shuf) × {len(chosen['sizes'])} 크기 × {chosen['seeds']} 시드(시나리오 {chosen_name}). V6 판정기는 results/v2/finetune/runs/* 디렉터리 수와 비교한다. zeroshot 은 run 이 아니다. 제외·재실행(시드+10)은 같은 이름 규칙으로 따로 세지 않는다",
               feasible=feasible, feasible_basis="새 기준(D-V5-14) + 고른 시나리오(§6.7)", feasible_criteria=crit_new,
               feasible_full_plan_36=scen[0][1]["within_72h"] and feasible,
               feasible_original=feasible_original, feasible_original_criteria=crit,
               feasible_history="원 기준(시스템 wired < 24 GB) 판정 false(24.67 GB) 를 본 뒤 감독이 증가분 기준으로 바꿨다(D-V5-14, turn 123). RQ4 test 는 보지 않은 상태. 원고·HANDOFF 에 그대로 적는다",
               wired_criterion_proposal=proposal, plan=plan, rq3_ft_scoring=rq3_block,
               command="/usr/bin/python3 scripts/v2/rq4_pilot.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(out, open(os.path.join(P, "pilot.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("sec_per_step", "wired_peak_gb", "projected_hours_total", "n_runs_planned", "feasible", "feasible_original")}
                     | {"criteria_new": {k: v["value"] for k, v in crit_new.items()}, "criteria_original": {k: v["value"] for k, v in crit.items()}, "inc_max": inc_max},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
