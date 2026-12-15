#!/usr/bin/env python3
"""reports/phase5.md 의 숫자 표를 결과 JSON 에서 직접 뽑아 채운다(손으로 옮겨 적지 않는다).

phase5.md 안의 <!-- BEGIN:<key> --> … <!-- END:<key> --> 사이를 아래 함수 출력으로 바꾼다(다시 돌려도 같은 결과).
표마다 출처 파일과 키를 첫 줄에 적는다. 값은 반올림만 하고 다른 가공은 하지 않는다.
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v7_report_numbers.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ST = os.path.join(ROOT, "results/v2/stats")
REPORT = os.path.join(ROOT, "reports/phase5.md")


def J(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def pp(x, d=3):
    return f"{100 * x:+.{d}f}" if x is not None else "—"


def p(x, d=3):
    return f"{100 * x:.{d}f}" if x is not None else "—"


def ci(c, d=3, sign=True):
    f = pp if sign else p
    return f"[{f(c[0], d)}, {f(c[1], d)}]"


def t_v2test():
    a = J("results/v2/phase2/test/analysis.json")
    q = a["q4"]
    L = ["출처 `results/v2/phase2/test/analysis.json` (confirmatory 1개 + 사전 규정 기술)", "",
         "| 항목 | 값 |", "|---|---|",
         f"| 토큰 / 분석 대상 | {a['n_tokens']:,} / {a['n_used']:,} (Zeroth test clean 457발화, 화자 10) |",
         f"| Q4 주 검정 wl3: 쓰인 오류 / 상태 | {q['primary_wl3']['n_error_used']} / {q['primary_wl3']['status']} |",
         f"| Q4 wl3 층화 AUC(기술값) | {q['primary_wl3']['stratified_auc']} |",
         f"| Q4 wl3t(기술) | 오류 {q['wl3t_repeat']['n_error_used']}, AUC {q['wl3t_repeat']['stratified_auc']} |",
         f"| Q4 wl3∪wl3t(기술, 편차 4) | 오류 {q['union_wl3_wl3t']['n_error_used']}, AUC {q['union_wl3_wl3t']['stratified_auc']}, 층 안 순열 단측 p {q['union_wl3_wl3t']['perm_p_one_sided']}(참고, 확증 검정 아님) |",
         f"| 화자 118 | wl3 오류 {a['speaker_118']['n_error_wl3']} / {q['primary_wl3']['n_error_used']}; 뺀 판 오류 {q['without_speaker_118_wl3']['n_error_used']}, AUC {q['without_speaker_118_wl3']['stratified_auc']} |",
         f"| Q6a | n {a['q6a']['n']}, 백분위 중앙 {a['q6a']['median_percentile']} → {a['q6a']['verdict']} |",
         f"| Q5 전체 | 정확도 {a['q5']['all']['accuracy']}, 균형 정확도 {a['q5']['all']['balanced_accuracy']}, 재현율 평 {a['q5']['all']['recall']['lenis']['recall']}·격 {a['q5']['all']['recall']['aspirated']['recall']}·경 {a['q5']['all']['recall']['fortis']['recall']} |",
         f"| Q5 오류 토큰 복원 wl3 | 분류기 {a['q5']['recovery']['wl3']['classifier']} (n {a['q5']['recovery']['wl3']['n']}), 다수 범주 기준선 {a['q5']['recovery']['wl3']['baseline_majority']} |",
         f"| 두 측정기 일치 | n {a['descriptive_agreement']['n']:,}, MAE {a['descriptive_agreement']['mae_ms']} ms, r {a['descriptive_agreement']['pearson_r']} |",
         f"| 문헌 재현 E1~E4 | " + ", ".join(f"{k} {v}" for k, v in a["descriptive_replication_final"].items() if not k.endswith("exclusion")) +
         f"; dev+train 과 같은가: {a['replication_same_verdict_as_devtrain']['same']} |"]
    return "\n".join(L)


def t_a():
    d = J("results/v2/stats/old_a_costmatched.json")
    L = ["출처 `results/v2/stats/old_a_costmatched.json` (post_hoc) · test 3,356항목 · CI 280군집", "",
         "| LLM | B_cm (4층) | C6 호출률 | E[CER] 비용 맞춘 무작위 | CER C6 | C6 − 무작위(비용 맞춤) pp | C6 − E[C3](호출률 맞춤) pp |",
         "|---|---|---|---|---|---|---|"]
    for llm, v in d["by_llm"].items():
        b = " · ".join(f"{x['B_cm']:.2f}" for x in v["by_layer"].values())
        r = " · ".join(f"{x['B_C6_call_rate']:.2f}" for x in v["by_layer"].values())
        c = v["C6_minus_random_costmatched"]["CL280"]; e = v["C6_minus_EC3_callrate_matched"]["CL280"]
        L.append(f"| {llm} | {b} | {r} | {p(v['pooled']['E_cer_random_costmatched'])}% | {p(v['pooled']['cer_C6'])}% | "
                 f"{pp(c['delta'])} {ci(c['ci95'])} | {pp(e['delta'])} {ci(e['ci95'])} |")
    return "\n".join(L)


def t_b():
    d = J("results/v2/stats/old_b_jev_cost.json")["pooled_4_layers"]
    L = ["출처 `results/v2/stats/old_b_jev_cost.json` `pooled_4_layers` (reexpression) · test 4층 × 839발화", "",
         "| LLM / 조건 | Gemini $ | Jev $ | 총 $ | Jev 비중 | 1,000발화당 총 $ |", "|---|---|---|---|---|---|"]
    for k in ("g38f/C2_llm_all", "g38f/C4_route_logprob", "g38f/C5_route_jev", "g38f/C6_route_ling_jev",
              "g35fl/C2_llm_all", "g35fl/C4_route_logprob", "g35fl/C5_route_jev", "g35fl/C6_route_ling_jev"):
        v = d[k]
        L.append(f"| {k} | {v['gemini_usd']:.4f} | {v['jev_usd']:.4f} | {v['total_usd']:.4f} | "
                 f"{'—' if not v['jev_share'] else f'{100 * v['jev_share']:.1f}%'} | {v['total_usd_per_1000_utts']:.4f} |")
    return "\n".join(L)


def t_c():
    d = J("results/v2/stats/old_c_cheap_router.json")["by_llm"]
    L = ["출처 `results/v2/stats/old_c_cheap_router.json` (post_hoc; AUROC 인용분은 prespecified_secondary) · CI 280군집", "",
         "| LLM | CER C4 / C5 / C6 | C5 − C4 pp | C6 − C4 pp | 총비용 C5 − C4 $ | 총비용 C6 − C4 $ |", "|---|---|---|---|---|---|"]
    for llm in ("g35fl", "g38f"):
        v = d[llm]
        L.append(f"| {llm} | {p(v['cer']['C4'])} / {p(v['cer']['C5'])} / {p(v['cer']['C6'])}% | "
                 f"{pp(v['C5_minus_C4']['CL280']['delta'])} {ci(v['C5_minus_C4']['CL280']['ci95'])} | "
                 f"{pp(v['C6_minus_C4']['CL280']['delta'])} {ci(v['C6_minus_C4']['CL280']['ci95'])} | "
                 f"{v['total_cost_diff_usd']['C5_minus_C4']:+.4f} | {v['total_cost_diff_usd']['C6_minus_C4']:+.4f} |")
    return "\n".join(L)


def t_d():
    d = J("results/v2/stats/old_d_whitespace.json")["variants"]
    L = ["출처 `results/v2/stats/old_d_whitespace.json` (post_hoc, AM-10 연장) · A2 727단위 부트스트랩", "",
         "| LLM | 정규화 판 | T1 C6 − E[C3] pp | T2 C6 − C0 pp | T3 C6 − C2 pp | T3 CI 상한 < 마진 |", "|---|---|---|---|---|---|"]
    for llm in ("g38f", "g35fl"):
        for name, v in d[llm].items():
            t = v["pooled"]
            L.append(f"| {llm} | {name} | {pp(t['T1']['delta'])} {ci(t['T1']['ci95'])} | {pp(t['T2']['delta'])} {ci(t['T2']['ci95'])} | "
                     f"{pp(t['T3']['delta'])} {ci(t['T3']['ci95'])} | {v['T3_ci95_upper_below_margin']} |")
    return "\n".join(L)


def t_e():
    d = J("results/v2/stats/old_e_tail_guard.json")
    L = ["출처 `results/v2/stats/old_e_tail_guard.json` (post_hoc; C0′·가드 없음 정의는 prespecified_secondary) · test", "",
         "| LLM | 판 | 4층 이득 G(편집) | 꼬리 삭제 | 대상 나머지 | 대상 밖 | 꼬리 몫 | wl3 clean 꼬리 몫 (꼬리/이득 편집) |",
         "|---|---|---|---|---|---|---|---|"]
    for llm in ("g38f", "g35fl"):
        v = d["by_llm"][llm]
        for k in ("C2_AM1", "C6_AM1", "C2_TH", "C6_TH"):
            q = v["pooled"][k]
            w = v["layers"]["wl3_clean"][k]
            L.append(f"| {llm} | {k} | {q['G_edits']:.0f} | {q['tail_deletion']:.0f} | {q['target_rest']:.0f} | {q['outside_target']:.0f} | "
                     f"{100 * q['tail_share_of_G']:.1f}% | {100 * w['tail_share_of_G']:.1f}% ({w['tail_deletion']:.0f}/{w['G_edits']:.0f}) |")
    L += ["", "| LLM | 분할/조건 | CER 가드 / 가드 없음 | 가드 없음 − 가드 pp | 거부 수 | 거부 중 AM-1 대상 | 거부된 출력이 꼬리를 지움 |",
          "|---|---|---|---|---|---|---|"]
    for llm in ("g38f", "g35fl"):
        for k, g in d["guard"][llm].items():
            L.append(f"| {llm} | {k} | {p(g['cer_guard'])} / {p(g['cer_noguard'])}% | {pp(g['noguard_minus_guard']['delta'])} "
                     f"{ci(g['noguard_minus_guard']['ci95'])} | {g['n_guard_rejected']} | {g['n_rejected_in_am1_target']} | "
                     f"{g['n_rejected_where_raw_output_deleted_tail']} |")
    return "\n".join(L)


def t_f():
    d = J("results/v2/stats/old_f_cluster_holm.json")
    g = d["families"]["g38f"]["family"]
    L = ["출처 `results/v2/stats/old_f_cluster_holm.json` (prespecified_secondary; 정확 부호 뒤집기 CI 만 post_hoc) · g38f", "",
         "| 대비 | Holm 입력 p | m_k | ci95(부트스트랩) pp | ci_holm(부호 뒤집기 역전) pp | 280군집 ci95 pp | Zeroth 10 부트스트랩 pp | Zeroth 10 정확 부호 뒤집기 pp |",
         "|---|---|---|---|---|---|---|---|"]
    z = d["zeroth_only_g38f"]
    for T in ("T1", "T2", "T3"):
        L.append(f"| {T} | {g[T]['p']:.6f} | {g[T]['m_k']} | {ci(g[T]['ci95'])} | {ci(g[T]['ci_holm'])} | "
                 f"{ci(d['cluster280_g38f'][T]['ci95'])} | {ci(z['speaker10_bootstrap'][T]['ci95'])} | {ci(z['speaker10_exact_signflip'][T]['ci_inv'])} |")
    r = d["reproduction"]
    L += ["", f"옛 값 재현: {r['n_checks']}건 중 실패 {r['n_fail']}. T3 ci_holm − ci95 = "
              f"{d['why_T3_holm_equals_ci95']['diff_lo_hi'][0]:+.2e} / {d['why_T3_holm_equals_ci95']['diff_lo_hi'][1]:+.2e}. "
              f"T3 를 α/1·α/2·α/3 에서 뒤집은 구간: " + "; ".join(f"{k}: {ci(v)}" for k, v in d['why_T3_holm_equals_ci95']['ci_inv_at_alpha_over_1_2_3'].items()) +
              f". 정확 CI / 부트스트랩 CI 폭 비: " + ", ".join(f"{T} {z['speaker10_exact_signflip'][T]['width_ratio_exact_over_boot']:.2f}" for T in ('T1', 'T2', 'T3'))]
    return "\n".join(L)


def t_g():
    d = J("results/v2/stats/old_g_decoding.json")
    L = ["출처 `results/v2/stats/old_g_decoding.json` (post_hoc) · test 3,356항목 · g35fl C2 · CI 280군집", "",
         "| 설정 | C0 CER | C2 CER | 이득 C0−C2 pp | 이득 − B_t0 이득 pp | C0 − B_t0 pp | TH-tail 발화 / 그 발화들의 꼬리 글자 | AM-1 | 빈 출력 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s, v in d["settings"].items():
        q = v["pooled"]
        gd = v.get("gain_minus_B_t0_gain"); c0 = v.get("C0_minus_B_t0")
        L.append(f"| {s} | {p(q['cer_C0'])}% | {p(q['cer_C2'])}% | {pp(v['gain_ci_CL280']['delta'])} {ci(v['gain_ci_CL280']['ci95'])} | "
                 f"{'—' if not gd else pp(gd['delta']) + ' ' + ci(gd['ci95'])} | {'—' if not c0 else pp(c0['delta']) + ' ' + ci(c0['ci95'])} | "
                 f"{q['th_tail_utts']} / {q['th_tail_chars_in_tail_utts']} | {q['am1_utts']} | {q['empty']} |")
    L += ["", "| 설정 | 층별 C0 CER (wl3 clean · wl3 noisy · wl3t clean · wl3t noisy) | 층별 RTF |", "|---|---|---|"]
    for s, v in d["settings"].items():
        L.append(f"| {s} | " + " · ".join(f"{p(x['cer_C0'], 2)}%" for x in v["per_layer"].values()) + " | " +
                 " · ".join(f"{x['rtf']:.3f}" for x in v["per_layer"].values()) + " |")
    L += ["", "| 설정 | 층별 이득 − B_t0 이득 pp [CI] (wl3 clean · wl3 noisy · wl3t clean · wl3t noisy) |", "|---|---|"]
    for s, v in d["settings"].items():
        if "by_layer" in v:
            L.append(f"| {s} | " + " · ".join(f"{pp(x['gain_minus_B_t0_gain']['delta'])} {ci(x['gain_minus_B_t0_gain']['ci95'])}" for x in v["by_layer"].values()) + " |")
    r = d["rtf_recheck_B_t0_dev_wl3_clean"]
    L += ["", f"RTF 기계 상태 보정(D-V7-13 결정, D-V7-16 결과): B_t0 dev wl3 clean {r['n']}발화 오늘 {r['rtf_today']:.3f} 대 10-26 {r['rtf_2026_10_26']:.3f} "
              f"(비 {r['ratio_today_over_old']:.2f}, hyp 같음 {r['hyp_identical']}/{r['n']}). 재교정 {d['recorrection']['n_calls']:,}호출 ${d['recorrection']['cost_usd']:.4f}."]
    sel = J("results/v2/decode_baseline/dev/selection.json")
    L += ["", "dev 선택(selection.json): " + "; ".join(f"{c['profile']} CER {p(c['cer'])}% TH-tail {c['th_tail']}" for c in sel["selection"]["candidates"]) +
          f" → {sel['selection']['chosen_D2']}"]
    return "\n".join(L)


def t_h():
    d = J("results/v2/stats/old_h_pareto.json")
    L = ["출처 `results/v2/stats/old_h_pareto.json` (reexpression) · test 56점", "", "| 층 | 비지배(총비용 기준, 오라클 제외) |", "|---|---|"]
    for k, v in d["nondominated_deployable"].items():
        L.append(f"| {k} | {', '.join(v['total_usd_per_1000'])} |")
    return "\n".join(L)


def t_i():
    d = J("results/v2/stats/old_i_errtype.json")
    L = ["출처 `results/v2/stats/old_i_errtype.json` (post_hoc) · test 4층 C0 편집 " + f"{d['sum_equals_D1_total']:,}", "",
         "| Kiwi \\ 자모 | " + " | ".join(d["col_totals_jamo5"].keys()) + " | 합 |", "|---" * 7 + "|"]
    for k, row in d["cross_kiwi_by_jamo5_C0_test"].items():
        L.append(f"| {k} | " + " | ".join(str(v) for v in row.values()) + f" | {d['row_totals_kiwi'][k]} |")
    L.append("| 합 | " + " | ".join(str(v) for v in d["col_totals_jamo5"].values()) + f" | {d['sum_equals_D1_total']} |")
    L += ["", "| 조건 | 자모5 계열(+모음 변화 포함) 고침률 (고침/C0) | 종성 | 모음 | 기타 대치 | 계열 악화 건수 | 삽입 연산 C0→출력 |", "|---|---|---|---|---|---|---|"]
    for k, v in d["fix_worse_jamo5_test"].items():
        s = v["series"]
        L.append(f"| {k} | {s['fix_rate']:.3f} ({s['fixed']}/{s['fixed'] + s['kept'] + s['changed_to_other_error']}) | "
                 f"{v['coda']['fix_rate']:.3f} | {v['vowel']['fix_rate']:.3f} | {v['other_sub']['fix_rate']:.3f} | {s['worse_count']} | "
                 f"{v['insdel_space']['insertion_ops_C0']}→{v['insdel_space']['insertion_ops_out']} |")
    return "\n".join(L)


def t_jkl():
    d = J("results/v2/stats/old_jkl_reexpress.json")
    L = ["출처 `results/v2/stats/old_jkl_reexpress.json` (reexpression)", "", "| 항목 | 값 |", "|---|---|"]
    for k, g in d["j_condition_G"].items():
        L.append(f"| (j) condition G {k} | CER(C0)−CER(C2) {pp(g['delta_C0_minus_C2'])} pp {ci(g['ci95'])}, 문턱 Δ_pooled/(1−B̄) = {pp(g['threshold'])} pp "
                 f"(B̄ {g['B_bar']:.3f}) → 옛 사전 규정(PREREG D-67)의 «해석 가능» 판정값 {g['interpretable']} |")
    for k, v in d["k_model_versions"].items():
        L.append(f"| (k) {k} | {v['n_calls']:,}호출, ${v['cost_usd']:.3f}, {v['first_ts'][:16]} ~ {v['last_ts'][:16]} |")
    L.append(f"| (l) FLEURS 오염 I-12(옛 사전 지정 2차) | 조건 값 {d['l_contamination']['I12_condition_true']} ({d['l_contamination']['I12_def']}) |")
    return "\n".join(L)


def t_rq12():
    d = J("results/v2/stats/rq1_rq2_cluster_ci.json")
    L = ["출처 `results/v2/stats/rq1_rq2_cluster_ci.json` (prespecified_secondary, 280군집 정의) · test", "",
         "| 층 | 계열 혼동 / 문자 오류 | 비중 % [CI] | 기회당 % [CI] |", "|---|---|---|---|"]
    for k, v in d["rq1"].items():
        if k.endswith("test"):
            s, o = v["share_of_char_errors"], v["per_opportunity_spelling"]
            L.append(f"| {k} | {s['num']} / {s['den']:,} | {p(s['delta'])} {ci(s['ci95'], sign=False)} | {p(o['delta'])} {ci(o['ci95'], sign=False)} |")
    L += ["", "| 층·조건·LLM | C0 계열 혼동(V1 정의: 초성 계열 안 대치, 모음 같음) | 고침 | 새로 만듦 | 고친 비율 % [CI] |", "|---|---|---|---|---|"]
    for k, v in d["rq2_series"].items():
        f = v["fixed_share_of_C0_series"]
        L.append(f"| {k} | {v['series_C0']} | {v['fixed']} | {v['new']} | {'—' if not f else p(f['delta'], 1) + ' ' + ci(f['ci95'], 1, False)} |")
    return "\n".join(L)


def t_rq3():
    d = J("results/v2/stats/rq3_summary.json")
    L = ["출처 `results/v2/stats/rq3_summary.json` ← `results/v2/phase3/cue_weights.json` (confirmatory) · confirm 141항목·4,573자극/모델", "",
         "| 모델 | 단계 | β_VOT [CI] | β_F0 [CI] | w_F0 [CI] | Holm p | H3c |", "|---|---|---|---|---|---|---|"]
    for n, m in d["models"].items():
        L.append(f"| {n} | {m['stage']} | {m['vot_coef']} {m['vot_ci']} | {m['f0_coef']} {m['f0_ci']} | {m['w_f0']} {m['w_f0_ci']} | {m['holm_p']} | {m['H3c']} |")
    return "\n".join(L)


def t_rq4():
    d = J("results/v2/stats/rq4_summary.json")
    L = ["출처 `results/v2/stats/rq4_summary.json` ← `results/v2/finetune/stats/rq4_confirm.json` (confirmatory, 그래프 절차 α = 0.05) · test nonoverlap 839발화 × 2층, 10h, 시드 3", "",
         "| 대비 | A → B | 지표 | 상대 감소 % | 판정 CI % | 단측 p | 원고 상태 |", "|---|---|---|---|---|---|---|"]
    for K, v in d["confirmatory"].items():
        st = "검정 안 함(가중 0, 편차 2) — 기술값" if K.startswith("K3") else "미기각"
        L.append(f"| {K} | {v['A']} → {v['B']} | {v['metric'][0]} | {100 * v['rel_reduction']:+.2f} | "
                 f"[{100 * v['decision_ci'][0]:+.2f}, {100 * v['decision_ci'][1]:+.2f}] | {'—' if K.startswith('K3') else f'{v['p_signflip_one_sided']:.3f}'} | {st} |")
    L.append(f"\n기각 순서: {d['rejection_order']} (빈 목록 = 기각 없음). CER 비열등(마진 +0.15 pp): " +
             "; ".join(f"{k} {v['cer_b_minus_a_pp']:+.2f} pp 판정 CI [{v['decision_ci'][0]:+.2f}, {v['decision_ci'][1]:+.2f}] → 비열등 {bool(v['noninferior'])}"
                       for k, v in d["cer_noninferiority"].items()))
    return "\n".join(L)


def t_free():
    pth = os.path.join(ST, "rq3_free_decode.json")
    if not os.path.exists(pth):
        log = os.path.join(ROOT, "results/v2/phase3/free_decode_confirm_stdout.log")
        last = [l.strip() for l in open(log, encoding="utf-8") if l.startswith("whisper-")][-1:] if os.path.exists(log) else []
        return f"**진행 중** — `results/v2/stats/rq3_free_decode.json` 없음. 마지막 진행 줄: {last[0] if last else '—'}"
    d = J("results/v2/stats/rq3_free_decode.json")
    L = ["출처 `results/v2/stats/rq3_free_decode.json` (prespecified_secondary, 세부는 편차 5)", "",
         "| 모델 | lenis·aspirated 출력 비율 | 기타·삭제·빈 출력 | 조건부 일치율(분모) | w_F0 자유 [CI] (항목 수) | w_F0 강제 [CI] | 칸 r |", "|---|---|---|---|---|---|---|"]
    for n, v in d["models"].items():
        r = v["free_cat_rates"]
        ag = v["agree_given_free_in_lenis_aspirated"]; w = v["w_F0_free_conditional_logit"]; f = v["w_F0_forced_cue_weights_json"]
        L.append(f"| {n} | {p(r['lenis'] + r['aspirated'], 1)}% (격 {p(r['aspirated'], 1)}%) | {p(r['other_onset'] + r['target_deleted'] + r['empty_output'] + r['fortis'], 1)}% | "
                 f"{'—' if ag['rate'] is None else f'{ag['rate']:.3f}'} ({ag['denominator_free_in_lenis_aspirated']}) | "
                 f"{'—' if w['point'] is None else f'{w['point']:.3f}'} [{w['ci95_item_bootstrap'][0]:.3f}, {w['ci95_item_bootstrap'][1]:.3f}] ({w['n_items']}) | {f['w_f0']} {f['w_f0_ci']} | "
                 f"{'—' if v['pearson_r_cells_free_vs_forced'] is None else f'{v['pearson_r_cells_free_vs_forced']:.2f}'} |")
    return "\n".join(L)


def t_free_summary():
    pth = os.path.join(ST, "rq3_free_decode.json")
    if not os.path.exists(pth):
        return "자유 디코딩(2차)은 진행 중이다."
    d = J("results/v2/stats/rq3_free_decode.json")["models"]
    w = [(n.replace("whisper-", ""), v["w_F0_free_conditional_logit"]) for n, v in d.items()]
    ag = [v["agree_given_free_in_lenis_aspirated"]["rate"] for v in d.values()]
    import math
    lo = math.floor(1000 * min(x["ci95_item_bootstrap"][0] for _, x in w)) / 1000      # 내림: «이상» 문장이 참이 되게
    return (f"자유 전사(사전 지정 2차, 검정 없음)에서 평·격 출력에 대한 F0 비중의 점추정은 0.5 를 넘었고 95% CI 하한은 {lo:.3f} 이상이었다(조건부 로지스틱 w_F0 " +
            ", ".join(f"{n} {x['point']:.3f} [{x['ci95_item_bootstrap'][0]:.3f}, {x['ci95_item_bootstrap'][1]:.3f}]" for n, x in w) +
            f", 항목 {w[0][1]['n_items']}개). 평·격 출력의 범주는 강제 선택과 {100 * min(ag):.1f}~{100 * max(ag):.1f}% 같았다.")


def t_summary():
    r12 = J("results/v2/stats/rq1_rq2_cluster_ci.json")["rq1"]
    sh = [v["share_of_char_errors"] for k, v in r12.items() if k.endswith("test")]
    r3 = J("results/v2/stats/rq3_summary.json")["models"]
    r4 = J("results/v2/stats/rq4_summary.json")["confirmatory"]
    a = J("results/v2/stats/old_a_costmatched.json")["by_llm"]
    b = J("results/v2/stats/old_b_jev_cost.json")["pooled_4_layers"]
    c = J("results/v2/stats/old_c_cheap_router.json")["by_llm"]["g35fl"]
    e = J("results/v2/stats/old_e_tail_guard.json")["by_llm"]
    g = J("results/v2/stats/old_g_decoding.json")["settings"]
    q4 = J("results/v2/phase2/test/analysis.json")["q4"]["primary_wl3"]
    ups = [100 * v["decision_ci"][1] for v in r4.values()]
    L = [
        f"1. **RQ1 진단**: test 4층에서 Whisper 의 평·격·경 계열 혼동은 문자 오류의 {p(min(x['delta'] for x in sh), 2)}~{p(max(x['delta'] for x in sh), 2)}% 였다"
        f"(4층, 280군집 CI 상한 ≤ {p(max(x['ci95'][1] for x in sh), 2)}%). 브리프의 2% 기준보다 작아, 이 혼동만 고쳐서는 CER 이 크게 줄 수 없다.",
        f"2. **RQ2 텍스트 교정(옛 실험 재분석, post_hoc)**: g38f 에서 라우터(C6)와 무작위 라우팅의 CER 차(C6 − 무작위)는 비용을 맞추면 {pp(a['g38f']['C6_minus_random_costmatched']['CL280']['delta'])} pp "
        f"{ci(a['g38f']['C6_minus_random_costmatched']['CL280']['ci95'])} 로, 호출률만 맞춘 옛 비교({pp(a['g38f']['C6_minus_EC3_callrate_matched']['CL280']['delta'])} pp)의 절반이 안 된다. "
        f"싼 교정기 g35fl 에서는 Jev 판정이 총비용의 {100 * b['g35fl/C6_route_ling_jev']['jev_share']:.0f}% 를 차지하고, log-prob 라우터와 CER 차가 "
        f"{pp(c['C6_minus_C4']['CL280']['delta'])} pp {ci(c['C6_minus_C4']['CL280']['ci95'])} 였다.",
        f"3. **RQ3 모델 분석(확증)**: 사전학습 3모델 모두 F0 를 VOT 보다 크게 썼다(w_F0 " + ", ".join(f"{m['w_f0']}" for m in r3.values()) +
        "; Holm 뒤 H3c 사전 기준 충족). 산출 음향의 이상적 관찰자 값 0.862 보다는 낮다. " + t_free_summary(),
        f"4. **RQ4 지식 주입(확증)**: 검정한 4대비(K1·K2)는 모두 기각되지 않았고(K3 2대비는 가중 0 으로 검정하지 않음), 6대비의 판정 CI 가 모두 20% 이상의 상대 감소를 배제했다"
        f"(상한 {min(ups):.1f}~{max(ups):.1f}%). F0 어댑터는 계열 혼동이 표준 미세조정보다 점추정으로 {abs(100 * r4['K2s']['rel_reduction']):.1f}% 많았다(이 방향은 검정하지 않았다).",
        f"5. **꼬리 환각과 디코딩 설정(post_hoc)**: 전체 교정 이득 중 꼬리 삭제 몫은 4층 합산으로 g38f {100 * e['g38f']['pooled']['C2_AM1']['tail_share_of_G']:.1f}%·"
        f"g35fl {100 * e['g35fl']['pooled']['C2_AM1']['tail_share_of_G']:.1f}% 지만, 꼬리가 몰린 large-v3 clean 층에서는 "
        f"g38f {100 * e['g38f']['layers']['wl3_clean']['C2_AM1']['tail_share_of_G']:.0f}%(꼬리 {e['g38f']['layers']['wl3_clean']['C2_AM1']['tail_deletion']:.0f} / 순이득 {e['g38f']['layers']['wl3_clean']['C2_AM1']['G_edits']:.0f} 편집)·"
        f"g35fl {100 * e['g35fl']['layers']['wl3_clean']['C2_AM1']['tail_share_of_G']:.0f}%(꼬리 {e['g35fl']['layers']['wl3_clean']['C2_AM1']['tail_deletion']:.0f} / 순이득 {e['g35fl']['layers']['wl3_clean']['C2_AM1']['G_edits']:.0f} 편집, "
        f"나머지 본문 {e['g35fl']['layers']['wl3_clean']['C2_AM1']['target_rest']:+.0f}) 였다. "
        f"디코딩 설정을 바꿨을 때 g35fl 이득의 차는 4층 합산 {pp(g['D1']['gain_minus_B_t0_gain']['delta'])} pp {ci(g['D1']['gain_minus_B_t0_gain']['ci95'])}(D1)·"
        f"{pp(g['D2_a1_p400']['gain_minus_B_t0_gain']['delta'])} pp {ci(g['D2_a1_p400']['gain_minus_B_t0_gain']['ci95'])}(D2)로 0 근처였지만, 층별로는 갈렸다"
        f"(D1 large-v3 clean {pp(g['D1']['by_layer']['wl3_clean']['gain_minus_B_t0_gain']['delta'])} pp, D2 turbo babble {pp(g['D2_a1_p400']['by_layer']['wl3t_noisy']['gain_minus_B_t0_gain']['delta'])} pp "
        f"{ci(g['D2_a1_p400']['by_layer']['wl3t_noisy']['gain_minus_B_t0_gain']['ci95'])}). "
        "합산 차가 0 근처라는 것이 꼬리가 이득과 무관하다는 뜻은 아니다. 사전 규칙으로 고른 VAD 는 꼬리를 거의 자르지 않았고, 라이브러리 기본 설정은 꼬리를 문장 반복으로 바꿔 교정기도 지우지 못했다. "
        f"V2 음향 확증 Q4 는 쓰인 오류가 {q4['n_error_used']}건으로 사전 하한 8 에 못 미쳐 검정하지 않았다(기술값만 있다).",
    ]
    return "\n".join(L)


def t_audit():
    d = J("results/v2/stats/v7_definition_audit.json")
    r = J("results/v2/stats/v7_audit_recount.json")
    rs = d["recount_summary"]
    L = [f"출처 `results/v2/stats/v7_definition_audit.json`(정의 대조 {d['n_items']}항목, 불일치 {d['n_mismatch']}: {', '.join(d['mismatches'])}) · "
         "`results/v2/stats/v7_audit_recount.json`(독립 재계산, `scripts/v2/v7_audit_recount.py`, v7_stats 를 가져오지 않음)", "",
         "| 재계산 | 내용 | 결과 |", "|---|---|---|",
         f"| R1 | C1 출력 = C0 출력(4층 × 1,265행, 원문 그대로) | {rs['R1_C1_equals_C0_raw']} |",
         f"| R2 | (e) wl3 clean 꼬리 분해를 새 꼬리 함수로 다시 셈(g38f·g35fl) | 일치 {rs['R2_tail_decomposition_match']} |",
         f"| R3 | TH 분해 등식 e(C0″)=e(C0)−L 을 실제로 잘라 대조(3설정 × 4층) | 위반 {rs['R3_identity_violations']}, 발화 수 일치 {rs['R3_tail_utts_match']} |",
         f"| R4 | (a) 예산·B_cm 을 runs cost_usd 합(층 합계 USD)으로 다시 계산 | 일치 {rs['R4_units_match']} |",
         f"| R5 | confusions.csv 에서 test 계열 혼동 V1 정의 / +모음 / 편집 행 | {rs['R5']['series_v1']} / {rs['R5']['series_plus_vowel']} / {rs['R5']['n_edit_rows_test']:,} |",
         f"| R6 | metrics.json CER 대 runs 에서 다시 잰 CER(12칸) | 일치 {rs['R6_cer_match']} |", "",
         "| 양 | 분자 | 분모 | 같은 집합 | 같은 이름의 다른 계산 |", "|---|---|---|---|---|"]
    for x in d["rows"]:
        L.append(f"| {x['quantity']} | {x['numerator']} | {x['denominator']} | {'예' if x['same_set'] else '**아니오**'} | {x['same_name_elsewhere']} |")
    return "\n".join(L)


KEYS = {"audit": t_audit, "summary": t_summary, "v2test": t_v2test, "a": t_a, "b": t_b, "c": t_c, "d": t_d, "e": t_e, "f": t_f, "g": t_g, "h": t_h, "i": t_i,
        "jkl": t_jkl, "rq12": t_rq12, "rq3": t_rq3, "rq4": t_rq4, "free": t_free}


def main():
    s = open(REPORT, encoding="utf-8").read()
    n = 0
    for k, fn in KEYS.items():
        pat = re.compile(r"(<!-- BEGIN:%s -->\n)(?:.*?\n)?(<!-- END:%s -->)" % (re.escape(k), re.escape(k)), re.S)
        if not pat.search(s):
            sys.exit(f"phase5.md 에 BEGIN:{k} 자리가 없다")
        s = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), s)
        n += 1
    open(REPORT, "w", encoding="utf-8").write(s)
    print(f"표 {n}개 채움 → {os.path.relpath(REPORT, ROOT)}")


if __name__ == "__main__":
    main()
