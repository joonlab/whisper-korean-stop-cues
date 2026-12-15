#!/usr/bin/env python3
"""V7 정의 대조 점검(turn 142) — 독립 재계산. v7_stats·v7_decode_select·옛 src/stats 를 가져오지 않는다.
원자료(results/runs, stt/*/hyp.jsonl, results/v2/phase1/confusions.csv, results/cost_total.json, results/metrics.json,
results/v2/decode_baseline)에서 새로 센다. 정규화는 평가 정의 그 자체인 src/textnorm.normalize 만 쓴다.

R1 C1 출력 = C0 출력인가(4층, test·dev, 문자열 그대로 / 정규화 후)
R2 (e) g35fl·g38f wl3 clean C2 꼬리 분해: AM-1 대상·꼬리 편집·순이득·나머지(새 꼬리 길이 함수, 끝 삽입 역추적)
R3 (g) TH 분해의 등식 e(C0″) = e(C0) − L 을 실제로 잘라 다시 잰 값과 대조(B_t0·D1·D2, test 4층)
R4 (a) 예산 단위: runs cost_usd 합(층 합계)으로 C2·C6 Gemini 비용을 다시 더해 cost_total 과 대조, B_cm 재계산
R5 계열 혼동 정의: confusions.csv(V1 산출, cmd_i 와 독립)에서 test 의 series_onset·series_onset+coda 수(157 기대)와
   +vowel 포함 수(210 기대), 편집 행 수(Σ D1 18,979 기대)
R6 CER 두 원천: metrics.json 의 C0·C2(g35fl·g38f) test CER 과 runs 에서 새로 잰 CER
출력: results/v2/stats/v7_audit_recount.json (v7_definition_audit.json 이 인용)
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v7_audit_recount.py
"""
import csv
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from textnorm import normalize  # noqa: E402
from rapidfuzz.distance import Levenshtein as RL  # noqa: E402

LAY = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]


def jl(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def lev(a, b):
    """새 구현: 단순 DP(rapidfuzz 와 따로) — 두 구현이 같은지도 본다."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def tail_len(h, r):
    """새 구현: 가장 긴 끝 삽입. h 의 접미사 h[k:] 를 통째로 삽입으로 보고 h[:k] 를 r 에 맞춘 비용 + (|h|-k) 가
    전체 최소 편집과 같은 가장 작은 k 를 찾는다 → L = |h| - k."""
    full = RL.distance(h, r)
    for k in range(len(h) + 1):
        if RL.distance(h[:k], r) + (len(h) - k) == full:
            return len(h) - k
    return 0


def am1(segs):
    if not segs:
        return False
    m = min(s["seek"] for s in segs)
    return any(s["seek"] != m and (s["no_speech_prob"] or 0) > 0.6 for s in segs)


def main():
    man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/manifest.jsonl"), encoding="utf-8")}
    test = sorted(i for i, x in man.items() if x["split"] == "test")
    out = {}
    # R1
    r1 = {}
    for e, n in LAY:
        c0 = jl(os.path.join(ROOT, f"results/runs/C0_raw__{e}__{n}__none.jsonl"))
        c1 = jl(os.path.join(ROOT, f"results/runs/C1_ling_rules__{e}__{n}__none.jsonl"))
        ids = sorted(c0)
        r1[f"{e}_{n}"] = {"n": len(ids), "raw_equal": sum(c0[i]["out"] == c1[i]["out"] for i in ids),
                          "norm_equal": sum(normalize(c0[i]["out"]) == normalize(c1[i]["out"]) for i in ids),
                          "c1_keys_sample": sorted(set(c1[ids[0]].keys()))}
    out["R1_C1_equals_C0"] = r1
    # R2
    r2 = {}
    for llm in ("g38f", "g35fl"):
        hyp = jl(os.path.join(ROOT, "stt/wl3/clean/hyp.jsonl"))
        c0 = jl(os.path.join(ROOT, "results/runs/C0_raw__wl3__clean__none.jsonl"))
        c2 = jl(os.path.join(ROOT, f"results/runs/C2_llm_all__wl3__clean__{llm}.jsonl"))
        G = tail = rest = outside = 0
        ntg = ndel = 0
        c0_eq_hyp = 0
        for i in test:
            ref = normalize(man[i]["ref"])
            c0_eq_hyp += c0[i]["out"] == hyp[i]["hyp"]
            e0 = RL.distance(ref, normalize(c0[i]["out"]))
            e2 = RL.distance(ref, normalize(c2[i]["out"]))
            G += e0 - e2
            segs = hyp[i]["segments"]
            if am1(segs):
                ntg += 1
                m = min(s["seek"] for s in segs)
                c0p = "".join(s["text"] for s in segs if not (s["seek"] != m and s["no_speech_prob"] > 0.6))
                e0p = RL.distance(ref, normalize(c0p))
                Lc2 = tail_len(normalize(c2[i]["out"]).replace(" ", ""), ref.replace(" ", ""))
                k = Lc2 < 4
                ndel += k
                tail += (e0 - e0p) if k else 0
                rest += (e0 - e2) - ((e0 - e0p) if k else 0)
            else:
                outside += e0 - e2
        r2[llm] = {"n_target": ntg, "n_tail_deleted": ndel, "G": G, "tail_deletion": tail, "target_rest": rest,
                   "outside": outside, "C0_runs_equal_stt_hyp": c0_eq_hyp, "n": len(test)}
    st = json.load(open(os.path.join(ROOT, "results/v2/stats/old_e_tail_guard.json"), encoding="utf-8"))
    for llm in r2:
        d = st["by_llm"][llm]["layers"]["wl3_clean"]["C2_AM1"]
        r2[llm]["json"] = {k: d[k] for k in ("n_target", "n_target_tail_deleted", "G_edits", "tail_deletion", "target_rest", "outside_target")}
        r2[llm]["match"] = (r2[llm]["n_target"] == d["n_target"] and r2[llm]["n_tail_deleted"] == d["n_target_tail_deleted"] and
                            r2[llm]["G"] == d["G_edits"] and r2[llm]["tail_deletion"] == d["tail_deletion"] and
                            r2[llm]["target_rest"] == d["target_rest"] and r2[llm]["outside"] == d["outside_target"])
    out["R2_tail_decomposition_wl3_clean"] = r2
    # R3
    r3 = {"settings": {}}
    TB = os.path.join(ROOT, "results/v2/decode_baseline/test")
    for s in ("B_t0", "D1", "D2_a1_p400"):
        viol = checked = 0
        lsum = 0
        for e, n in LAY:
            h = jl(os.path.join(ROOT, f"stt/{e}/{n}/hyp.jsonl")) if s == "B_t0" else jl(os.path.join(TB, s, f"{e}_{n}", "hyp.jsonl"))
            for i in test:
                hs = normalize(h[i]["hyp"] if h[i].get("status", "ok") == "ok" else "").replace(" ", "")
                rs = normalize(man[i]["ref"]).replace(" ", "")
                if not hs:
                    continue
                L = tail_len(hs, rs)
                if L >= 4:
                    checked += 1
                    lsum += L
                    if RL.distance(rs, hs[:len(hs) - L]) != RL.distance(rs, hs) - L:
                        viol += 1
        r3["settings"][s] = {"n_tail_utts": checked, "tail_chars": lsum, "identity_violations": viol}
    g = json.load(open(os.path.join(ROOT, "results/v2/stats/old_g_decoding.json"), encoding="utf-8"))["settings"]
    for s, v in r3["settings"].items():
        v["json_tail_utts"] = g[s]["pooled"]["th_tail_utts"]
        v["json_tail_chars_in_tail_utts"] = g[s]["pooled"]["th_tail_chars_in_tail_utts"]; v["json_tail_chars_all"] = g[s]["pooled"]["th_tail_chars_all"]
    out["R3_TH_identity"] = r3
    # R4
    ct = {(r["cond"], r["engine"], r["noise"], r["llm"]): r for r in json.load(open(os.path.join(ROOT, "results/cost_total.json")))["rows"]}
    a = json.load(open(os.path.join(ROOT, "results/v2/stats/old_a_costmatched.json"), encoding="utf-8"))["by_llm"]
    r4 = {}
    for llm in ("g38f", "g35fl"):
        for e, n in LAY:
            c2 = jl(os.path.join(ROOT, f"results/runs/C2_llm_all__{e}__{n}__{llm}.jsonl"))
            c6 = jl(os.path.join(ROOT, f"results/runs/C6_route_ling_jev__{e}__{n}__{llm}.jsonl"))
            g2 = sum(float(c2[i].get("cost_usd") or 0) for i in test)
            g6 = sum(float(c6[i].get("cost_usd") or 0) for i in test)
            jev = ct[("C6_route_ling_jev", e, n, llm)]["jev_usd"]
            B = min(1.0, (g6 + jev) / g2)
            r4[f"{llm}|{e}_{n}"] = {"c2_gemini_runs_sum": g2, "c2_gemini_cost_total": ct[("C2_llm_all", e, n, llm)]["gemini_usd"],
                                    "c6_gemini_runs_sum": g6, "c6_gemini_cost_total": ct[("C6_route_ling_jev", e, n, llm)]["gemini_usd"],
                                    "jev_layer_total": jev, "B_cm_recount": B, "B_cm_json": a[llm]["by_layer"][f"{e}_{n}"]["B_cm"],
                                    "unit": "모두 층 합계 USD(839발화)"}
    out["R4_costmatched_units"] = r4
    # R5
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/v2/phase1/confusions.csv"), encoding="utf-8")) if r["split"] == "test"]
    out["R5_series_definitions"] = {"n_edit_rows_test": len(rows),
                                    "series_v1": sum(r["error_class"] in ("series_onset", "series_onset+coda") for r in rows),
                                    "series_plus_vowel": sum(r["error_class"] in ("series_onset", "series_onset+coda", "series_onset+vowel") for r in rows)}
    # R6
    M = json.load(open(os.path.join(ROOT, "results/metrics.json")))
    r6 = {}
    for e, n in LAY:
        ref = {i: normalize(man[i]["ref"]) for i in test}
        N = sum(max(len(ref[i]), 1) for i in test)
        for cond, llm in (("C0_raw", "none"), ("C2_llm_all", "g35fl"), ("C2_llm_all", "g38f")):
            rr = jl(os.path.join(ROOT, f"results/runs/{cond}__{e}__{n}__{llm}.jsonl"))
            E = sum(RL.distance(ref[i], normalize(rr[i]["out"])) for i in test)
            m = [x for x in M if x["cond"] == cond and x["engine"] == e and x["noise"] == n and x["llm"] == llm
                 and x["split"] == "test" and x["dataset"] == "ALL"][0]
            r6[f"{cond}|{llm}|{e}_{n}"] = {"recount": E / N, "metrics_json": m["cer"], "n_ref_chars_recount": N, "n_ref_chars_json": m["n_ref_chars"]}
    out["R6_cer_two_sources"] = r6
    # 두 Levenshtein 구현 일치(표본)
    smp = test[:60]
    out["lev_impl_check"] = sum(lev(normalize(man[i]["ref"]), normalize(jl(os.path.join(ROOT, "results/runs/C0_raw__wl3__clean__none.jsonl"))[i]["out"]))
                                == RL.distance(normalize(man[i]["ref"]), normalize(jl(os.path.join(ROOT, "results/runs/C0_raw__wl3__clean__none.jsonl"))[i]["out"]))
                                for i in smp[:20])
    out["command"] = " ".join([sys.executable, os.path.abspath(__file__)])
    out["git_commit"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out["analysis_status"] = "reexpression"
    out["plan_commit"] = "4840162f70ebc4334d62ea035391f76dbb177cf2"
    p = os.path.join(ROOT, "results/v2/stats/v7_audit_recount.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])


# ---------------------------------------------------------------- 정의 대조표(코드를 읽고 정리, turn 142)
# 각 항목: 산출 위치 · 분자 · 분모 · 같은 집합인가 · 같은 이름의 다른 계산 · 점검 결과(재계산 R# 또는 assert)
TABLE = [
    ("RQ1 계열 혼동 비중", "rq1_rq2_cluster_ci.rq1.*.share_of_char_errors", "rec['ser'] = series_onset + series_onset+coda (V1 FAMILIES)", "Σ D1 (공백 포함 편집)", True,
     "자모5 «계열»(+vowel) 210 은 old_i_errtype — 이름 구분함(D-V7-20)", "R5 157 일치, V1 summary 8칸 assert"),
    ("RQ1 기회당 오류율", "rq1.*.per_opportunity_spelling", "rec['ser']", "Σ opp:spelling|*|* (정답 초성 계열 음절)", True, "—", "V1 summary den 8칸 assert"),
    ("RQ2 계열 고친 비율", "rq1_rq2_cluster_ci.rq2_series.*.fixed_share_of_C0_series", "C0 위치 a∈FAMILIES[series] 이고 출력 b=None", "rec['ser'] (같은 정의)", True,
     "turn 141 전에는 분자가 자모5 계열이었다(D-V7-20 정정)", "CI 상한 ≤ 1 assert"),
    ("자모5 고침률", "old_i_errtype.fix_worse_jamo5_test.*.*.fix_rate", "fixed", "fixed + kept + changed_to_other_error (a∈그룹인 위치)", True, "RQ2 고친 비율과 계열 정의가 다름(표 머리에 명시)", "—"),
    ("교차표 합", "old_i_errtype.cross_kiwi_by_jamo5_C0_test", "analyze_utt rows(align_lex 연산)", "Σ D1", True, "Kiwi 옛 표(editops 귀속)와 칸 1:1 아님(부록 D)", "assert 18,979, R5 일치"),
    ("CER(M3)", "old_g·old_c·old_d(m3)·old_a", "Σ Levenshtein(normalize(ref), normalize(out)) 공백 포함", "Σ max(len(normalize(ref)),1)", True,
     "metrics.json cer 와 같은 정의", "R6 12칸 일치(1e-6), n_ref_chars 48,412 일치"),
    ("전체 교정 이득 G(편집)", "old_e_tail_guard.by_llm.*.pooled.C2_AM1.G_edits", "Σ (e_C0 − e_C2)", "— (편집 수)", True,
     "old_g gain(pp) = G/Σn: g35fl 619/193,648 = 0.320 pp, g38f 3,222/193,648 = condition G 1.664 pp", "R2 wl3 clean 일치"),
    ("꼬리 삭제 몫", "old_e_tail_guard.*.C2_AM1.tail_share_of_G", "Σ_T [L(C2)<4]·(e_C0 − e_C0′)", "G(전체 발화)", True,
     "몫 > 100% 가능(대상 밖·나머지가 음수일 때) — 편집 수와 함께 씀(D-V7-17)", "R2 일치, 부분합 assert"),
    ("AM-1 대상 발화", "old_e(n_target)·old_g(am1_utts)·selection(am1_utts)", "첫 창 아닌 segment 중 no_speech_prob > 0.6 이 있는 발화", "—", True,
     "세 곳 같은 규칙(test B_t0 133 = 129+4+0+0)", "R2 n_target 129 일치"),
    ("TH-tail 발화", "old_g·selection·old_e(TH 판)", "L ≥ 4 (최적 정렬 끝 삽입이 가장 긴 것)", "—", True, "—", "R3 발화 수 3설정 일치"),
    ("TH-tail 글자", "old_g.settings.*.pooled.th_tail_chars_* · selection.profiles.*.per_layer.*.th_tail_chars", "Σ L", "—", False,
     "**불일치 발견(D-V7-22)**: 옛 키 th_tail_chars 는 모든 발화의 L 합(1~3 포함)인데 표에서 «TH-tail 발화 / 글자»로 나란히 써 L≥4 발화의 합으로 읽혔다. old_g 는 두 키로 나눴고 보고서는 대상 발화 합을 쓴다. dev selection.json 은 커밋된 선택 기록이라 그대로 두고(선택 규칙은 발화 수만 씀) 키 뜻을 decisions 에 적었다",
     "R3 대상 발화 합 1,092·2,167·1,223 일치"),
    ("TH 분해 등식", "old_g.settings.*.tail_decomposition_TH", "e(C0″) = e(C0) − L", "—", True, "—", "R3 위반 0"),
    ("비용 맞춘 B_cm", "old_a_costmatched.by_llm.*.by_layer.*.B_cm", "예산 = 층 C6 Gemini$ + 층 Jev$", "층 C2 Gemini$", True,
     "무작위 쪽에 Jev 가 없는 것이 정의(무작위 라우팅은 판정을 부르지 않는다). 단위 모두 층 합계 USD", "R4 runs cost_usd 합 = cost_total, B_cm 8칸 일치"),
    ("Jev 비중", "old_b_jev_cost.pooled_4_layers.*.jev_share · F5 캡션", "Jev$", "총$", True,
     "범위가 다름: 요약 56% = g35fl C6 4층 합산, F5 55–60% = g35fl C5·C6 층별 범위. 각 문장에 범위를 적음", "assert(합 = 총, 1.5e-6)"),
    ("C1 = C0", "F5 캡션·old_h", "C1 runs out", "C0 runs out", True, "—", "R1 4층 × 1,265행 원문 그대로 같음"),
    ("C6 호출률", "old_a.by_layer.B_C6_call_rate · old_c.call_rate", "llm_called 행 수", "839(층) / 3,356(합산)", True, "합산 0.575 = 층 평균", "—"),
    ("가드 없음 − 가드", "old_e_tail_guard.guard.*.noguard_minus_guard", "Σ e(가드 없음 출력) − Σ e(runs out)", "Σ n", True, "가드 없음 출력 = 로그 parsed(ok·parse_ok), 아니면 C0", "—"),
    ("w_F0", "rq3_summary · rq3_ft_cue_weights · rq3_free_decode(예정)", "|β_F0|", "|β_VOT| + |β_F0|", True,
     "강제: 혼합모형 계수(141항목) / 미세조정: 41항목 시드 평균 / 자유: 조건부 로지스틱 — 그림·표에서 표본·모형을 구분", "F2 두 패널 분리"),
    ("F3 효과(nat)", "rq3_fig_effects.json", "칸 평균 ΔL 차", "—", True, "—", "F3 스크립트 assert(JSON ↔ 캡션)"),
    ("F4 시드 평균 M_s", "F4 ← runs/*/metrics.json confusion_rate", "ser", "opp_sp(clean+noisy)", True, "rq4_confirm descriptive_rates 와 같은 값", "F4 assert 1e-9"),
    ("F6 일치도(test)", "F6 ← test/tokens.csv", "|AutoVOT − A|", "포함 토큰 수", True, "analysis.json descriptive_agreement 와 같은 규칙", "F6 assert(n·MAE·r). dev+train 판은 대조할 JSON 이 없다(그림 안 값만)"),
    ("F8 pp", "F8 ← old_e + metrics n_ref_chars", "편집", "층 n_ref_chars 48,412", True, "—", "R6 n_ref_chars 일치"),
    ("RQ4 상대 감소", "rq4_summary.confirmatory.*.rel_reduction", "1 − rate_B/rate_A", "—", True, "음수 = B 오류 더 많음(캡션에 명시)", "F7 assert"),
]


def write_table():
    rec = json.load(open(os.path.join(ROOT, "results/v2/stats/v7_audit_recount.json"), encoding="utf-8"))
    rows = [dict(zip(("quantity", "where", "numerator", "denominator", "same_set", "same_name_elsewhere", "check"), t)) for t in TABLE]
    body = {"command": " ".join([sys.executable, os.path.abspath(__file__), "table"]),
            "git_commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "analysis_status": "reexpression", "plan_commit": "4840162f70ebc4334d62ea035391f76dbb177cf2",
            "n_items": len(rows), "n_mismatch": sum(not r["same_set"] for r in rows),
            "mismatches": [r["quantity"] for r in rows if not r["same_set"]], "rows": rows,
            "recount_summary": {
                "R1_C1_equals_C0_raw": all(v["raw_equal"] == v["n"] for v in rec["R1_C1_equals_C0"].values()),
                "R2_tail_decomposition_match": all(v["match"] for v in rec["R2_tail_decomposition_wl3_clean"].values()),
                "R3_identity_violations": sum(v["identity_violations"] for v in rec["R3_TH_identity"]["settings"].values()),
                "R3_tail_utts_match": all(v["n_tail_utts"] == v["json_tail_utts"] for v in rec["R3_TH_identity"]["settings"].values()),
                "R4_units_match": all(abs(v["B_cm_recount"] - v["B_cm_json"]) < 1e-6 and abs(v["c2_gemini_runs_sum"] - v["c2_gemini_cost_total"]) < 1e-5
                                      for v in rec["R4_costmatched_units"].values()),
                "R5": rec["R5_series_definitions"],
                "R6_cer_match": all(abs(v["recount"] - v["metrics_json"]) < 1e-6 for v in rec["R6_cer_two_sources"].values()),
                "lev_impl_agree_of_20": rec["lev_impl_check"]}}
    p = os.path.join(ROOT, "results/v2/stats/v7_definition_audit.json")
    json.dump(body, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("정의 대조", body["n_items"], "항목 · 불일치", body["n_mismatch"], body["mismatches"], body["recount_summary"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        write_table()
    else:
        main()
