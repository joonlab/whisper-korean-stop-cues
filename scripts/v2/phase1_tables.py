"""V1 표 생성(turn 102) — results/v2/phase1/summary.json · positive_control.json → results/v2/phase1/tables.md
W1~W6(phase1_plan.md §7) 판정도 여기서 기계적으로 한다 → results/v2/phase1/w_rules.json
재현: .venv/bin/python scripts/v2/phase1_tables.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "v2", "phase1")
S = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
PH = S.get("post_hoc_turn103", {})
PC = json.load(open(os.path.join(OUT, "positive_control.json"), encoding="utf-8"))
LAYS = ["wl3|clean", "wl3|noisy", "wl3t|clean", "wl3t|noisy"]
CATS = ("lenis", "aspirated", "fortis")
KO = {"lenis": "평음 lenis", "aspirated": "격음 aspirated", "fortis": "경음 fortis"}


def pc(x, d=2):
    return "—" if x is None else f"{100 * x:.{d}f}"


def ci(r, d=2):
    if r["est"] is None:
        return "—"
    return f"{pc(r['est'], d)} [{pc(r['lo'], d)}, {pc(r['hi'], d)}]"


def nd(r):
    return f"{r['num']}/{r['den']}"


L = []
w = L.append

w("## T1. 계열 혼동 비중·천장 (층 × 분할, 두 데이터셋 합침)\n")
w("비중 = 계열 혼동 수 ÷ D1(M1 CER 편집 수), % · 천장 = 계열 혼동을 다 고쳤을 때 CER 감소(pp) · 괄호는 군집 부트스트랩 95% CI(B=10,000)\n")
w("| 층 | 분할 | 발화 | CER % | 혼동/D1 | 비중 % [CI] | 천장 pp [CI] | acoustic 만 비중 % [CI] | 고립 혼동만 비중 % [CI] (하한 쪽) |")
w("|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        a = S["by_layer"][f"{lay}|{sp}"]["all"]
        nutt = S["rq2_text_correction"].get(f"{lay}|{sp}|C2|g38f", {}).get("n_utt", "")
        w(f"| {lay} | {sp} | {nutt} | {pc(a['cer']['est'])} | {nd(a['share_of_char_errors'])} | {ci(a['share_of_char_errors'])} | "
          f"{ci(a['ceiling_cer_reduction'], 3)} | {ci(a['share_acoustic_only'])} | {ci(a['share_isolated'])} |")
w("")

w("## T2. 데이터셋별 비중 % [CI]\n")
w("| 층 | 분할 | Zeroth | FLEURS |")
w("|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        b = S["by_layer"][f"{lay}|{sp}"]
        w(f"| {lay} | {sp} | {ci(b['zeroth']['share_of_char_errors'])} ({nd(b['zeroth']['share_of_char_errors'])}) | "
          f"{ci(b['fleurs']['share_of_char_errors'])} ({nd(b['fleurs']['share_of_char_errors'])}) |")
w("")

w("## T3. 기회당 오류율 (test, 범주별, 위치 합침): 혼동 수/기회 수, % [CI]\n")
w("기회 = 정답에서 그 범주 초성인 음절 수. 철자판은 정답 철자 초성, 표면판은 정답 g2pk2 표면 초성(표면판 분자는 acoustic 혼동만).\n")
w("| 층 | 기준 | " + " | ".join(KO[c] for c in CATS) + " |")
w("|---|---|---|---|---|")
for lay in LAYS:
    a = S["by_layer"][f"{lay}|test"]["all"]
    for b in ("spelling", "surface"):
        w(f"| {lay} | {b} | " + " | ".join(f"{nd(a[f'rate|{b}|{c}|all'])} = {ci(a[f'rate|{b}|{c}|all'], 3)}" for c in CATS) + " |")
w("")

w("## T4. 위치별 (test, 범주 합침, 점추정): 혼동/기회\n")
w("| 층 | 기준 | 어절 첫 음절 | 어중 | 어중 평음 유성 환경 자리(G2P 텍스트 규칙) |")
w("|---|---|---|---|---|")
for lay in LAYS:
    a = S["by_layer"][f"{lay}|test"]["all"]
    for b in ("spelling", "surface"):
        cell = []
        for ps in ("initial", "medial"):
            nu = sum(a[f"rate|{b}|{c}|{ps}"]["num"] for c in CATS)
            de = sum(a[f"rate|{b}|{c}|{ps}"]["den"] for c in CATS)
            cell.append(f"{nu}/{de} = {pc(nu / de if de else None, 3)}%")
        vs = nd(a["voiced_site_rate"]) + " = " + ci(a["voiced_site_rate"], 3) if b == "surface" else ""
        w(f"| {lay} | {b} | {cell[0]} | {cell[1]} | {vs} |")
w("")

w("## T5. 종성 (coda) 과 모음: 비중은 D1 대비 %, 기회당은 종성 있는 정답 음절 대비 %\n")
w("| 층 | 분할 | 계열 혼동 비중 | coda_diff 비중 | coda_neutral 비중 | coda_diff / 종성 기회 | 모음 / 음절 |")
w("|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        a = S["by_layer"][f"{lay}|{sp}"]["all"]
        w(f"| {lay} | {sp} | {ci(a['share_of_char_errors'])} | {ci(a['coda_diff_share'])} ({a['coda_diff_share']['num']}) | "
          f"{ci(a['coda_neutral_share'])} ({a['coda_neutral_share']['num']}) | {ci(a['coda_diff_per_coda_opp'], 3)} | {ci(a['vowel_per_syl'], 3)} |")
w("")

w("## T6. 철자 기준 vs 표면 기준 (건수)\n")
w("| 층 | 분할 | 철자 혼동 | acoustic | orthographic | ref_convention | unknown | 모음까지 바뀐 것 | 고립 | 표면 라벨 범위 | MFA 판: 덮인 혼동 / acoustic / orthographic / unknown |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        v = S["spelling_vs_surface"][f"{lay}|{sp}"]
        m = v["mfa_dict_version"]
        w(f"| {lay} | {sp} | {v['series_spelling']} | {v['acoustic']} | {v['orthographic']} | {v['ref_convention']} | {v['unknown']} | "
          f"{v['series_incl_vowel_change']} | {v['series_isolated']} | {pc(v['surface_label_coverage'], 1)}% | "
          f"{m['series_in_covered_words']} / {m['acoustic']} / {m['orthographic']} / {m['unknown']} |")
w("")
w("기회 수(철자 → 표면, test wl3 clean 정답 = 모든 층 같은 정답): " + ", ".join(
    f"{KO[c]} {S['spelling_vs_surface']['wl3|clean|test']['opportunities_spelling'][c]} → "
    f"{S['spelling_vs_surface']['wl3|clean|test']['opportunities_surface'][c]}" for c in CATS) + "\n")

w("## T7. 성별 (test): 비중 % [CI] (발화 수)\n")
w("| 층 | 남 m | 여 f |")
w("|---|---|---|")
for lay in LAYS:
    x = S["by_sex"][f"{lay}|test"]
    w(f"| {lay} | {ci(x['m']['share_of_char_errors'])} ({x['m']['n_utt']}) | {ci(x['f']['share_of_char_errors'])} ({x['f']['n_utt']}) |")
w("")

w("## T8. Zeroth test 화자별: 계열 혼동 수 / D1 (네 층)\n")
spk = sorted(S["zeroth_speakers"]["wl3|clean|test"])
w("| 화자 | 성별 | 발화 | " + " | ".join(LAYS) + " |")
w("|---|---|---|" + "---|" * len(LAYS))
for s in spk:
    z = S["zeroth_speakers"]["wl3|clean|test"][s]
    w(f"| {s.split(':')[-1]} | {z['sex']} | {z['n_utt']} | " + " | ".join(
        f"{S['zeroth_speakers'][f'{lay}|test'][s]['series']}/{S['zeroth_speakers'][f'{lay}|test'][s]['D1']}" for lay in LAYS) + " |")
w("")

w("## T9. RQ2 텍스트 교정 (test): 계열 혼동: 고침 / 그대로 / 다른 오류로 / 새로 만듦 / 다른 오류→혼동\n")
w("| 층 | 조건 | 계열 | 고친 것 중 acoustic·orthographic | 종성(coda_diff+neutral) 고침/새로 | 모음 고침/새로 | 전체 repair/damage |")
w("|---|---|---|---|---|---|---|")
for lay in LAYS:
    for cond in ("C2", "C5", "C6"):
        for llm in ("g38f", "g35fl"):
            c = S["rq2_text_correction"].get(f"{lay}|test|{cond}|{llm}")
            if not c:
                continue
            def g(k, c=c):
                return c.get(k, 0)
            w(f"| {lay} | {cond} {llm} | {g('series|fixed')} / {g('series|kept')} / {g('series|changed_to_other_error')} / "
              f"{g('series|new')} / {g('series|new_from_other_error')} | {g('series|fixed|surface=acoustic')}·{g('series|fixed|surface=orthographic')} | "
              f"{g('coda|fixed')}/{g('coda|new')} | {g('vowel|fixed')}/{g('vowel|new')} | {g('repair_all')}/{g('damage_all')} |")
w("")

w("## T10. RQ2: Kiwi 유형별 계열 혼동 고침 비율 (test, 네 층·C2·C5·C6·두 LLM 합침)\n")
agg = {}
for k, c in S["rq2_text_correction"].items():
    if "|test|" not in k:
        continue
    for kk, v in c.items():
        if kk.startswith("series|") and "kiwi=" in kk:
            _, out, kt = kk.split("|")
            agg.setdefault(kt, {}).setdefault(out, 0)
            agg[kt][out] += v
w("| Kiwi 유형(정답 어절) | 고침 | 그대로 | 다른 오류로 | 고침 비율 |")
w("|---|---|---|---|---|")
for kt, d in sorted(agg.items()):
    f_, k_, o_ = d.get("fixed", 0), d.get("kept", 0), d.get("changed_to_other_error", 0)
    tot = f_ + k_ + o_
    w(f"| {kt[5:]} | {f_} | {k_} | {o_} | {pc(f_ / tot if tot else None, 1)}% (n={tot}) |")
w("\n같은 혼동이 조건·LLM 마다 다시 세어진 합이라 독립 표본이 아니다(비율은 기술용).\n")

w("## T11. 민감도: 정렬·분모·분자 (계열 혼동 비중 %, 점추정)\n")
w("| 층 | 분할 | E(주) | C | A | series_onset 만(사후) | D2 분모 | 모음 포함 | acoustic 만 |")
w("|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        v = S["sensitivity"][f"{lay}|{sp}"]
        sa = v["share_D1_by_alignment"]
        w(f"| {lay} | {sp} | {pc(sa['E'])} ({v['series_by_alignment']['E']}) | {pc(sa['C'])} ({v['series_by_alignment']['C']}) | "
          f"{pc(sa['A'])} ({v['series_by_alignment']['A']}) | {ci(PH['series_onset_only'][f'{lay}|{sp}']['series_onset_only'])} "
          f"({PH['series_onset_only'][f'{lay}|{sp}']['series_onset_only']['num']}) | {ci(v['share_D2'])} | {ci(v['share_incl_vowel'])} | {ci(v['share_acoustic'])} |")
w("")

w("## T12. D1 대조표 (유형 합 = D1)\n")
cls_order = ["deletion", "insertion", "space_del", "space_ins", "space_sub", "nonhangul", "vowel", "onset_other", "coda_diff",
             "coda_neutral", "multi", "series_onset", "series_onset+coda", "series_onset+vowel"]
w("| 층 | 분할 | D1 | 유형 합 | " + " | ".join(cls_order) + " |")
w("|---|---|---|---|" + "---|" * len(cls_order))
for sp in ("dev", "test"):
    for lay in LAYS:
        r = S["d1_reconciliation"][f"{lay}|{sp}"]
        w(f"| {lay} | {sp} | {r['D1']} | {r['sum_of_classes']} | " + " | ".join(str(r.get(c, 0)) for c in cls_order) + " |")
other = sorted({k for r in S["d1_reconciliation"].values() for k in r} - set(cls_order) - {"D1", "sum_of_classes"})
w(f"\n표에 없는 유형: {other if other else '없음'}\n")

w("## T13. 양성 대조 (positive_control.json)\n")
w("| 판 | 조건 | 정렬 | 심음 | 찾음 | 맞음 | 재현율 % | 정밀도 % |")
w("|---|---|---|---|---|---|---|---|")
for p, v in PC["P_a"].items():
    for m in "ECA":
        x = v[m]
        w(f"| P_a 합성 | 소음 {p} | {m} | {x['planted']} | {x['found']} | {x['hit']} | {pc(x['recall'], 1)} | {pc(x['precision'], 1)} |")
for lay, v in PC["P_b"].items():
    for m in "ECA":
        x = v[m]
        w(f"| P_b 실제 가설 | {lay} | {m} | {x['planted']} | — | {x['hit']} | {pc(x['recall'], 1)} | 새 오탐 {x['new_false']} |")
w("")
w("E 정렬 재현율, 소음 옆에 심은 것(±1 글자): " + ", ".join(
    f"{p} → {pc(v['E']['recall_by'].get('near_noise=True'), 1)}% (n={v['E']['n_by'].get('near_noise=True', 0)})"
    for p, v in PC["P_a"].items() if "near_noise=True" in v["E"]["n_by"]) + "\n")

w("## T14. Kiwi 30구역 재판독 (turn 049 표본, 자모 패턴만)\n")
w("| # | 층 | Kiwi 유형 | turn 049 판정 | 새 분류(유형: 건수) | 바뀐 자모 |")
w("|---|---|---|---|---|---|")
for r in S["kiwi_compare"]["rows"]:
    w(f"| {r['no']} | {r['layer']} | {r['kiwi_type']} | {r['audit_t049']} | "
      f"{', '.join(f'{k} {v}' for k, v in sorted(r['new_classes'].items()))} | {'; '.join(r['jamo_patterns'])} |")
w("")

w("## T16. 종성 세 칸 (사후, D-V1-6): coda_diff = coda_sub + coda_add + coda_drop\n")
w("coda_sub = 정답·가설 모두 종성이 있고 대표음이 다름(RQ4 표적), coda_add = 가설에만 종성, coda_drop = 정답에만 종성(조사·어미와 겹쳐 기술만). 비중은 D1 대비 %.\n")
w("| 층 | 분할 | coda_diff | coda_sub (비중 % [CI]) | coda_sub / 종성 기회 % [CI] | coda_add (비중) | coda_drop (비중) | 계열 혼동 비중 |")
w("|---|---|---|---|---|---|---|---|")
for sp in ("dev", "test"):
    for lay in LAYS:
        v = PH["coda_split"][f"{lay}|{sp}"]
        w(f"| {lay} | {sp} | {v['coda_diff']} | {v['coda_sub']} ({ci(v['coda_sub_share'])}) | {ci(v['coda_sub_per_coda_opp'], 3)} | "
          f"{v['coda_add']} ({pc(v['coda_add_share']['est'])}) | {v['coda_drop']} ({pc(v['coda_drop_share']['est'])}) | "
          f"{ci(S['by_layer'][f'{lay}|{sp}']['all']['share_of_char_errors'])} |")
w("")
w("## T17. Zeroth 화자 하나 빼기 (사후, test): 두 데이터셋 합친 계열 혼동 비중 %\n")
spk17 = [k for k in PH["loso_zeroth_speaker"]["wl3|clean"]["rows"] if k != "none"]
w("| 뺀 화자 | " + " | ".join(LAYS) + " |")
w("|---|" + "---|" * len(LAYS))
for s in ["none"] + spk17:
    w(f"| {'(안 뺌)' if s == 'none' else s.split(':')[-1]} | " + " | ".join(ci(PH['loso_zeroth_speaker'][l]['rows'][s]['combined']) for l in LAYS) + " |")
w("")
w("| 층 | 합친 비중 범위 % | Zeroth 만 비중 범위 % | CI 상한 최대 % | W1 이 바뀌나 |")
w("|---|---|---|---|---|")
for l in LAYS:
    v = PH["loso_zeroth_speaker"][l]
    w(f"| {l} | {pc(v['combined_range'][0])}~{pc(v['combined_range'][1])} | {pc(v['zeroth_only_range'][0])}~{pc(v['zeroth_only_range'][1])} | {pc(v['max_hi'])} | {v['W1_changes']} |")
w("")
q = PH["rq2_b_vs_a"]
w("## T18. RQ2 사후 지정 비교 하나 (D-V1-7, test 를 본 뒤): C2 g38f · test 4층 합친 계열 혼동 · 실단어(b) vs 비단어(a) 고침 비율\n")
w("| Kiwi 유형 | 인스턴스 | 고침 | 고침 비율 % |")
w("|---|---|---|---|")
for k in ("a_nonword", "b_realword", "e_num_prop", "c_particle"):
    n_, f_ = q["n_by_kiwi"].get(k, 0), q["fixed_by_kiwi"].get(k, 0)
    w(f"| {k} | {n_} | {f_} | {pc(f_ / n_ if n_ else None, 1)} |")
w(f"\n차이(b − a) = {pc(q['diff_b_minus_a'], 1)} pp, 군집 부트스트랩 95% CI [{pc(q['ci95'][0], 1)}, {pc(q['ci95'][1], 1)}] "
  f"(군집 {q['n_clusters']}개, B=10,000, 유효 {q['n_boot_valid']}). 인스턴스 합 {q['n_instances']}.\n")

# W 규칙
test = {lay: S["by_layer"][f"{lay}|test"]["all"] for lay in LAYS}
sh = {lay: test[lay]["share_of_char_errors"] for lay in LAYS}
W1 = all(sh[l]["hi"] < 0.02 for l in LAYS)
W2 = any(sh[l]["est"] >= 0.02 and sh[l]["lo"] >= 0.01 for l in LAYS if l.endswith("clean"))
W4 = {l: (test[l]["share_acoustic_only"]["est"] < 0.5 * sh[l]["est"]) if sh[l]["est"] else None for l in LAYS}
var = {}
for name, key in (("D2", "share_nospace_D2"), ("incl_vowel", "share_incl_vowel_change")):
    var[name] = all(test[l][key]["hi"] < 0.02 for l in LAYS)
for m in ("C", "A"):
    var["align_" + m + "(점추정)"] = all(S["sensitivity"][f"{l}|test"]["share_D1_by_alignment"][m] < 0.02 for l in LAYS)
W5 = any(v != W1 for v in var.values())
W6 = {l: test[l]["coda_diff_share"]["est"] > sh[l]["est"] for l in LAYS}
concl = "W1(혼동 드묾)" if W1 else ("W2(혼동 흔함)" if W2 else "W3(경계)")
wr = {"W1_all_test_layers_upper_ci_below_2pct": W1, "W2_clean_layer_ge_2pct_and_lo_ge_1pct": W2,
      "W3": (not W1 and not W2), "W4_acoustic_below_half_of_spelling": W4, "W5_variants_W1": var, "W5_flip": W5,
      "W6_coda_diff_gt_series": W6, "conclusion": concl,
      "dev_side_by_side": {l: S["by_layer"][f"{l}|dev"]["all"]["share_of_char_errors"] for l in LAYS},
      "test": {l: sh[l] for l in LAYS},
      "command": "./.venv/bin/python scripts/v2/phase1_tables.py",
      "summary_git_commit": S["git_commit"]}
json.dump(wr, open(os.path.join(OUT, "w_rules.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
w("## T15. W 규칙 기계 판정 (test, w_rules.json)\n")
w(f"- W1(4층 모두 CI 상한 < 2%): {W1}")
w(f"- W2(clean 층 하나 이상 ≥ 2% 이고 하한 ≥ 1%): {W2}")
w(f"- W4(acoustic 만 비중 < 철자 기준의 절반): {W4}")
w(f"- W5(민감도판 W1 판정): {var} → 뒤집힘 {W5}")
w(f"- W6(coda_diff 비중 > 계열 혼동 비중): {W6}")
w(f"- 결론: **{concl}**\n")
open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L[-8:]))

# ---------------------------------------------------------------- --render: 템플릿에 표를 끼워 reports/phase1.md
if "--render" in __import__("sys").argv:
    import re
    tb = "\n".join(L)
    secs = {m.group(1): "#### " + m.group(1) + "." + m.group(2).rstrip() + "\n"
            for m in re.finditer(r"^## (T\d+)\.(.*?)(?=^## T\d+\.|\Z)", tb, re.S | re.M)}
    tmpl = open(os.path.join(ROOT, "scripts", "v2", "phase1_report.tmpl.md"), encoding="utf-8").read()
    doc = re.sub(r"<!-- (T\d+) -->", lambda m: secs[m.group(1)], tmpl)
    assert "<!-- T" not in doc
    open(os.path.join(ROOT, "reports", "phase1.md"), "w", encoding="utf-8").write(doc)
    print("rendered reports/phase1.md", len(doc))
