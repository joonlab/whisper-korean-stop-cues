"""turn 157: 사전 지정 분석 전수 대조(reports/v9_prereg_coverage.md)에서 원고에 빠진 값을 모은다(멱등).

원천 JSON·CSV 에서 값을 다시 읽어 results/v2/stats/v9_prereg_coverage.json 에 평평한 키로 쓰고,
scripts/v2/v8_numbers_spec.tsv 에 매크로 행을 더한다(이미 있으면 건너뜀).
손으로 쓴 수 0: 모든 값은 아래 경로에서 읽거나 그 값으로 계산한다.
계산이 있는 것: (1) 상호작용 판의 confirm 자극 평균 지점 조건부 w_F0(사후, reports/phase3.md 9절 값과 assert),
(2) 조건별 dev 선택 실행 수(파일의 후보 목록 길이), (3) 확증 항목의 파찰음 수(candidates.csv phone × stimuli_manifest.csv).
usage: /usr/bin/python3 scripts/v2/v9p_coverage_values.py
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v2/stats/v9_prereg_coverage.json"
SPEC = ROOT / "scripts/v2/v8_numbers_spec.tsv"
SRC = "results/v2/stats/v9_prereg_coverage.json"


def J(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


V = {}      # key -> value
META = {}   # key -> (scale, decimals, sign, unit, status, definition)


def put(k, v, scale, dec, unit, status, d, sign=""):
    assert k.isalpha(), k
    assert v is not None, k
    if isinstance(v, float) and abs(v) < 1e-12:
        v = 0.0  # 부동소수 잔여(−2.2e−16)가 «−0.0» 으로 찍히지 않게
    V[k] = v
    META[k] = (scale, dec, sign, unit, status, d)


# ---------- 1. 음향 test 분석 (prereg/v2_phase2_test.md) ----------
A = J("results/v2/phase2/test/analysis.json")
q4 = A["q4"]
P2 = "prereg/v2_phase2_test.md"
put("PtSpkErr", A["speaker_118"]["n_error_wl3"], 1, 0, "count", "desc", f"wl3 clean test error tokens from Zeroth test speaker 118 (of 7 used); {P2} §2")
put("PtAuc", q4["primary_wl3"]["stratified_auc"], 1, 3, "AUC", "desc", f"stratified AUC of the Q4 primary analysis (wl3, clean), reported descriptively because 7 < 8 error tokens; {P2} §6")
put("PtAucNoSpk", q4["without_speaker_118_wl3"]["stratified_auc"], 1, 3, "AUC", "desc", f"stratified AUC without speaker 118 (2 error tokens); {P2} §7")
put("PtErrNoSpk", q4["without_speaker_118_wl3"]["n_error_used"], 1, 0, "count", "desc", f"error tokens without speaker 118; {P2} §7")
loso = [r["stratified_auc"] for r in q4["leave_one_speaker_out_wl3"]]
put("PtLosoLo", min(loso), 1, 3, "AUC", "desc", f"lowest stratified AUC when one error speaker is left out (3 error speakers); {P2} §7")
put("PtLosoHi", max(loso), 1, 3, "AUC", "desc", f"highest stratified AUC when one error speaker is left out; {P2} §7")
put("PtAucUnstrat", q4["unstratified_auc_wl3"], 1, 3, "AUC", "desc", f"unstratified AUC, wl3 clean; {P2} §7")
put("PtWltErr", q4["wl3t_repeat"]["n_error_used"], 1, 0, "count", "desc", f"wl3t clean error tokens used; {P2} §7")
put("PtWltAuc", q4["wl3t_repeat"]["stratified_auc"], 1, 3, "AUC", "desc", f"stratified AUC for wl3t clean (descriptive, 5 < 8); {P2} §7")
put("PtUnionErr", q4["union_wl3_wl3t"]["n_error_used"], 1, 0, "count", "desc", f"error tokens in the union of wl3 and wl3t; {P2} §7, deviation 4")
put("PtUnionAuc", q4["union_wl3_wl3t"]["stratified_auc"], 1, 3, "AUC", "desc", f"stratified AUC for the union of wl3 and wl3t (descriptive, not confirmatory); {P2} §7, deviation 4")
put("PtUnionP", q4["union_wl3_wl3t"]["perm_p_one_sided"], 1, 3, "p", "desc", f"one-sided within-stratum permutation p for the union (10,000 permutations), descriptive; {P2} §7, deviation 4")
CF = J("results/v2/phase2/cachefix_impact.json")
pw = J("results/v2/prereg_power/power.json")
g8 = [r for r in pw["q4"]["grid_normal"] if r["n_err"] == 8 and abs(r["auc_true"] - 0.595) < 1e-9]
assert len(g8) == 1
put("PtPower", g8[0]["power_normal"], 1, 2, "power", "desc", f"planned power of Q4 at 8 error tokens and true AUC 0.595 (normal approximation, 2,000 reps); results/v2/prereg_power/power.json; {P2} §6")
q5 = A["q5"]["all"]
put("PtQfAcc", q5["accuracy"], 1, 2, "accuracy", "desc", f"two-cue linear classifier accuracy on test tokens (all positions); {P2} §8 Q5")
put("PtQfBal", q5["balanced_accuracy"], 1, 2, "accuracy", "desc", f"balanced accuracy, same; {P2} §8 Q5")
for c, n in (("lenis", "Len"), ("aspirated", "Asp"), ("fortis", "For")):
    put(f"PtQfRec{n}", q5["recall"][c]["recall"], 1, 3 if c == "fortis" else 2, "recall", "desc", f"recall of {c} by the two-cue classifier; {P2} §8 Q5")
rc = A["q5"]["recovery"]
for key, n in (("wl3", "Wl"), ("wl3t", "Wlt")):
    put(f"PtRec{n}", rc[key]["classifier"], 1, 2, "share", "desc", f"share of {key} error tokens whose intended category the classifier recovers; {P2} §8 Q5")
    put(f"PtRecMaj{n}", rc[key]["baseline_majority"], 1, 2, "share", "desc", f"majority-category baseline for {key} error tokens; {P2} §8 Q5")
q6 = A["q6a"]
put("PtQsN", q6["n"], 1, 0, "count", "desc", f"acoustic error tokens in Q6a; {P2} §9")
put("PtQsMed", q6["median_percentile"], 1, 2, "percentile", "desc", f"median within-category percentile of the acoustic error tokens (rule: <= 0.25 = confirmed; verdict not confirmed); {P2} §9")

# ---------- 2. RQ3 (prereg/v2_phase3.md, amend_1~3) ----------
MC = J("results/v2/phase3/manipulation_check_rev1.json")
P3 = "prereg/v2_phase3.md"
STR = (("zeroth_dev", "ZD"), ("zeroth_train", "ZT"), ("fleurs_dev", "FD"))
REASONS = (("resynth_fail", "Rs"), ("vot_err", "Vot"), ("f0_err", "Fz"), ("voicing_drop", "Vd"), ("item_lt20", "Lt"), ("kept", "Kept"))
for s, sn in STR:
    for r, rn in REASONS:
        put(f"PqEx{rn}{sn}", MC["exclusions_by_stratum"][s].get(r, 0), 1, 0, "count", "desc", f"stimuli in stratum {s} ({'kept' if r == 'kept' else 'excluded for ' + r}), development and confirmation splits; results/v2/phase3/manipulation_check_rev1.json; {P3} §2 and prereg/v2_amend_2.md")
    put(f"PqItemFail{sn}", MC["resynth"][s]["fail"], 1, 0, "count", "desc", f"items in {s} failing the resynthesis quality check; {P3} §2")
    put(f"PqItemN{sn}", MC["resynth"][s]["n_items"], 1, 0, "count", "desc", f"candidate items in {s}; {P3} §2")
F0S = (("-6.5", "M"), ("6.5", "P"))
for st, sn in F0S:
    put(f"PqKeptFz{sn}", MC["exclusions_by_f0_step"][st]["kept"], 1, 0, "count", "desc", f"kept stimuli at F0 step {st} st; {P3} §4")
put("PqKeptFzZ", MC["exclusions_by_f0_step"]["0.0"]["kept"], 1, 0, "count", "desc", f"kept stimuli at F0 step 0 st; {P3} §4")
put("PqVotErrFzM", MC["exclusions_by_f0_step"]["-6.5"]["vot_err"], 1, 0, "count", "desc", f"stimuli excluded for VOT error at F0 step -6.5 st; {P3} §4")
put("PqItemsZT", MC["items_kept_by_stratum_split"]["zeroth_train"]["confirm"], 1, 0, "count", "desc", "confirmation items from Zeroth-Korean training-split speakers; possible exposure in pretraining (reports/phase3.md 11)")
put("PqOverlap", MC["chunk_overlap"]["stimuli"], 1, 0, "count", "desc", "stimuli whose inserted aspiration chunks overlap; prereg/v2_amend_2.md 1.2")
put("PqStimAll", MC["judge_criteria"]["n_stimuli"], 1, 0, "count", "desc", "all generated stimuli (development and confirmation); prereg/v2_amend_2.md")
br = MC["base_remeasure_vs_tokens_csv"]
put("PqRemN", br["n"], 1, 0, "count", "desc", "original tokens re-measured with the widened pitch range; prereg/v2_amend_2.md 1.1")
put("PqRemVot", br["vot_diff_gt5"], 1, 0, "count", "desc", "of these, VOT differs from the measurement table by more than 5 ms; prereg/v2_amend_2.md 1.1")
put("PqRemFz", br["f0_diff_gt1st"], 1, 0, "count", "desc", "of these, F0 differs by more than 1 semitone; prereg/v2_amend_2.md 1.1")

CW = J("results/v2/phase3/cue_weights.json")
MN = (("Small", 0), ("Large", 1), ("Turbo", 2))
for mn, i in MN:
    m = CW["models"][i]
    nm = m["name"]
    put(f"PqSatCen{mn}", m["saturation"]["central_grid"]["w_f0"], 1, 2, "weight", "prespecified_secondary", f"w_F0 on the central grid (saturation check (i)); {nm}; {P3} §6")
    put(f"PqSatGlm{mn}", m["saturation"]["fractional_glm"]["w_f0"], 1, 2, "weight", "prespecified_secondary", f"w_F0 of the fractional-response binomial GLM on sigma(L) (saturation check (ii)); {nm}; {P3} §6")
    put(f"PqSatShare{mn}", m["saturation"]["fractional_glm"]["share_p_below_001_or_above_099"], 100, 0, "%", "desc", f"share of stimuli with sigma(L) below 0.01 or above 0.99; {nm}; {P3} §6")
    d = m["descriptive"]
    b = d["boundary"]["raw"]
    tot = sum(v["n_item_curves"] for v in b["per_f0_step"].values())
    und = tot - sum(v["n_defined"] for v in b["per_f0_step"].values())
    put(f"PqBndUndef{mn}", und, 1, 0, "count", "desc", f"(item, F0 step) curves on which the 50% crossing is undefined; {nm}; prereg/v2_amend_3.md 2.1")
    put(f"PqBndTot{mn}", tot, 1, 0, "count", "desc", f"(item, F0 step) curves; {nm}; prereg/v2_amend_3.md 2.1")
    ic = d["item_intercept"]["by_category"]
    put(f"PqIcLen{mn}", ic["lenis"]["q"][2], 1, 1, "log-odds", "desc", f"median item intercept (item fixed-effect OLS) for lenis items; {nm}; prereg/v2_amend_3.md 2.2")
    put(f"PqIcAsp{mn}", ic["aspirated"]["q"][2], 1, 1, "log-odds", "desc", f"median item intercept for aspirated items; {nm}; prereg/v2_amend_3.md 2.2")
    fl = d["corner_flips"]
    put(f"PqFlipLen{mn}", fl["lenis"]["share"], 100, 0, "%", "desc", f"share of lenis items whose L changes sign at the most aspirated corner (VOT 100 ms, F0 +6.5 st); {nm}; prereg/v2_amend_3.md 2.2")
    put(f"PqFlipAsp{mn}", fl["aspirated"]["share"], 100, 0, "%", "desc", f"share of aspirated items whose L changes sign at the most lenis corner (VOT 25 ms, F0 -6.5 st); {nm}; prereg/v2_amend_3.md 2.2")
    sp = d["item_slopes_vs_abs_intercept"]
    put(f"PqRhoF{mn}", sp["rho_bf0_absintercept"], 1, 2, "rho", "desc", f"Spearman correlation of item F0 slope with |item intercept|; {nm}; prereg/v2_amend_3.md 2.4(b)")
    put(f"PqRhoFP{mn}", sp["p_bf0"], 1, 3, "p", "desc", f"its uncorrected p; {nm}; prereg/v2_amend_3.md 2.4(b)")
    put(f"PqRhoV{mn}", sp["rho_bvot_absintercept"], 1, 2, "rho", "desc", f"Spearman correlation of item VOT slope with |item intercept|; {nm}; prereg/v2_amend_3.md 2.4(b)")
    bc = J(f"results/v2/phase3/backend_check_{nm}.json")
    put(f"PqDl{mn}", bc["max_abs_dL"] * 1000, 1, 2, "1e-3 nat", "desc", f"maximum |L_CPU - L_MPS| on development stimuli, in units of 10^-3; {nm}; prereg/v2_amend_1.md 3")
bm = CW["between_model_w_f0"]
for key, n in (("large-v3 − small", "LS"), ("turbo − large-v3", "TL")):
    put(f"PqDiff{n}", bm[key]["point"], 1, 2, "weight", "prespecified_secondary", f"difference in w_F0 ({key}); {P3} §7", sign="sign")
    put(f"PqDiff{n}Lo", bm[key]["ci"][0], 1, 2, "weight", "prespecified_secondary", f"lower 95% item-bootstrap CI of the difference ({key}); {P3} §7", sign="sign")
    put(f"PqDiff{n}Hi", bm[key]["ci"][1], 1, 2, "weight", "prespecified_secondary", f"upper 95% item-bootstrap CI of the difference ({key}); {P3} §7", sign="sign")
FT = J("results/v2/phase3/ft/rq3_ft_cue_weights.json")
put("PqFtLinkP", FT["auxiliary_hypothesis_f0_vs_std"]["p_onesided_gt0"], 1, 4, "p", "prespecified_secondary", f"one-sided bootstrap p for w_F0(F0 adapter) - w_F0(standard) > 0 at 10 h (outside the Holm family); {P3} §7")
put("PqFtB", FT["B"], 1, 0, "count", "desc", "bootstrap replicates of the fine-tuned cue-weight analysis")

# 상호작용 판 평균 지점 조건부 w_F0 (사후; reports/phase3.md 9절)
VOT_SD, F0_SD = CW["scale"]["vot_ms_per_unit"], CW["scale"]["f0_st_per_unit"]
rows = [r for r in csv.DictReader(open(ROOT / "results/v2/phase3/stimuli_manifest.csv", encoding="utf-8")) if r["split"] == "confirm" and r["excluded"] == "0"]
assert len(rows) == CW["models"][0]["n_stimuli"], len(rows)
mv = sum(float(r["measured_vot_ms"]) for r in rows) / len(rows) / VOT_SD
mf = sum(float(r["measured_f0_st"]) for r in rows) / len(rows) / F0_SD
assert abs(mv - 2.779) < 5e-4 and abs(mf - 0.147) < 5e-4, (mv, mf)
put("PqMeanVot", mv * VOT_SD, 1, 1, "ms", "desc", "mean measured VOT of the confirmation stimuli")
expect = {"Small": 0.613, "Large": 0.607, "Turbo": 0.661}
for mn, i in MN:
    bb = CW["models"][i]["descriptive"]["subsets"]["interaction_vot_x_f0"]["beta"]
    sv = abs(bb["vot_n"] + bb["vot_x_f0"] * mf)
    sf = abs(bb["f0_n"] + bb["vot_x_f0"] * mv)
    w = sf / (sv + sf)
    assert abs(w - expect[mn]) < 6e-4, (mn, w)
    put(f"PhIxMeanW{mn}", w, 1, 2, "weight", "post_hoc", f"w_F0 from the conditional slopes of the interaction model at the mean confirmation stimulus (VOT {mv * VOT_SD:.1f} ms); point estimate only; computed after the confirmation results (reports/phase3.md 9, prereg_deviations.md turn 117)")

# 파찰음 수
cand = {r["token_id"]: r["phone"] for r in csv.DictReader(open(ROOT / "results/v2/phase3/candidates.csv", encoding="utf-8"))}
items = {}
for r in rows:
    items[r["item_id"]] = cand[r["source_token"]]
assert len(items) == CW["models"][0]["n_items"]
aff = sum(1 for p in items.values() if p.startswith("tɕ"))
put("PqAffItems", aff, 1, 0, "count", "desc", "confirmation items whose onset is an affricate (MFA phone tɕ, tɕʰ, tɕʷ); results/v2/phase3/candidates.csv × stimuli_manifest.csv")

# ---------- 3. RQ4 (prereg/v2_phase4.md, amend_4·5) ----------
C = J("results/v2/finetune/stats/rq4_confirm.json")
P4 = "prereg/v2_phase4.md"
for k in ("K1s", "K1c", "K2s", "K2c", "K3s", "K3c"):
    c = C["confirmatory"][k]
    n = k.replace("K1", "KOne").replace("K2", "KTwo").replace("K3", "KThree").replace("s", "S").replace("c", "C")
    put(f"Pf{n}P", c["p_signflip_one_sided"], 1, 2, "p", "confirmatory" if k[:2] != "K3" else "desc", f"one-sided cluster sign-flip p of {k}{' (K3: weight zero, not tested; descriptive)' if k[:2] == 'K3' else ''}; {P4} §6.2")
    put(f"Pf{n}Clean", c["clean_only"]["rel_reduction"], 100, 1, "%", "prespecified_secondary", f"relative reduction of {k} on clean audio only; {P4} §6.1 sensitivity", sign="sign")
    for ds, dn in (("zeroth", "Zo"), ("fleurs", "Fl")):
        put(f"Pf{n}{dn}", c["by_dataset"][ds]["rel_reduction"], 100, 1, "%", "prespecified_secondary", f"relative reduction of {k} on {ds} only; {P4} §6.3 sensitivity", sign="sign")
    put(f"Pf{n}Sent", c["fleurs_sent_group_clusters"]["rel_reduction"], 100, 1, "%", "prespecified_secondary", f"relative reduction of {k} with FLEURS sentence-group clusters (280); {P4} §6.2", sign="sign")
    put(f"Pf{n}SentP", c["fleurs_sent_group_clusters"]["p_signflip_one_sided"], 1, 2, "p", "prespecified_secondary", f"its one-sided sign-flip p; {P4} §6.2")
    lo = list(c["leave_one_speaker_out"].values())
    put(f"Pf{n}LosoLo", min(lo), 100, 1, "%", "prespecified_secondary", f"lowest relative reduction of {k} when one Zeroth test speaker is left out; {P4} §6.3", sign="sign")
    put(f"Pf{n}LosoHi", max(lo), 100, 1, "%", "prespecified_secondary", f"highest relative reduction of {k} when one Zeroth test speaker is left out; {P4} §6.3", sign="sign")
    put(f"Pf{n}Noisy", c["events_share_noisy"], 100, 0, "%", "desc", f"share of {k} events from the babble layer; {P4} §6.3")
    S2 = J("results/v2/finetune/stats/rq4_secondary_last_ckpt.json")["secondary"][k]
    put(f"Pl{n}", S2["rel_reduction"], 100, 1, "%", "prespecified_secondary", f"relative reduction of {k} at the last checkpoint (step 250); seed mean, layers pooled; prereg/v2_amend_4.md 2.2", sign="sign")
    put(f"Pl{n}Lo", S2["descriptive_ci"][0], 100, 1, "%", "prespecified_secondary", f"lower limit of its descriptive interval (wider of bootstrap and jackknife); prereg/v2_amend_4.md 2.2", sign="sign")
    put(f"Pl{n}Hi", S2["descriptive_ci"][1], 100, 1, "%", "prespecified_secondary", f"upper limit of its descriptive interval; prereg/v2_amend_4.md 2.2", sign="sign")
for cond, cn in (("zeroshot|0h", "Zs"), ("std|10h", "Std"), ("aux|10h", "Aux"), ("f0|10h", "Fz"), ("aux_shuf|10h", "Shuf")):
    put(f"PfSurf{cn}", C["descriptive_rates"][f"{cond}|clean+noisy|surface"]["rate"], 100, 3, "%", "desc", f"series confusions per surface-based opportunity, {cond}, layers pooled, seed mean; {P4} §5 secondary metric")
assert C["cer_noninferiority"]["K1"]["noninferior_at_0p10_descriptive"] == 0 and C["cer_noninferiority"]["K2"]["noninferior_at_0p10_descriptive"] == 0
put("PfOppZeroth", C["confirmatory"]["K1s"]["opp_share_zeroth"], 100, 0, "%", "desc", f"share of series opportunities from Zeroth-Korean (weight of the pooled rate); {P4} §6.3")
put("PfSeedRateLoKThreeC", min((1 - b / a) for a, b in zip(C["confirmatory"]["K3c"]["seed_rates_A"], C["confirmatory"]["K3c"]["seed_rates_B"])), 100, 2, "%", "desc", "lowest seed-wise relative reduction of K3c; prereg_deviations.md deviation 3", sign="sign")
put("PfSeedRateHiKThreeC", max((1 - b / a) for a, b in zip(C["confirmatory"]["K3c"]["seed_rates_A"], C["confirmatory"]["K3c"]["seed_rates_B"])), 100, 2, "%", "desc", "highest seed-wise relative reduction of K3c; prereg_deviations.md deviation 3", sign="sign")
sc = [s for s in pw["rq4"]["scenarios"] if s["speaker_cv"] == 0.0 and s["p_new"] == 0.1 and s["metric"] == "series_per_opp_spelling"]
low = [s for s in sc if s["source"] == "V1 dev wl3|clean"]
mid = [s for s in sc if abs(s["base_rate"] - 0.005) < 1e-12]
assert len(low) == 1 and len(mid) == 1
put("PfMdeSerLow", low[0]["mde80_relative_reduction"], 100, 0, "%", "desc", f"planned minimum relative reduction of series confusions detectable with power 0.8 at the large-v3 development clean base rate ({low[0]['base_rate']}), speaker CV 0, new-error share 0.1; results/v2/prereg_power/power.json; {P4} §6.4")
put("PfMdeSerMid", mid[0]["mde80_relative_reduction"], 100, 0, "%", "desc", f"same at an assumed base rate of 0.5% (closest planned row to the whisper-small rates); {P4} §6.4")
put("PfMdeBaseLow", low[0]["base_rate"], 100, 3, "%", "desc", "development clean base rate of series confusions used in that row (large-v3)")
fs = C["v5_plan"]["scenarios"]["full_3seeds"]
assert fs["within_72h"] is False
put("PfFullH", fs["total_with_v5_h"], 1, 1, "h", "desc", f"projected computing time with the full training pool, including the pilot; {P4} §6.7 branch 1")
mech = J("results/v2/finetune/stats/rq4_secondary_last_ckpt.json")["mechanism_runs"]
def mean(xs):
    xs = list(xs); return sum(xs) / len(xs)
for cond, cn in (("aux", "Aux"), ("aux_shuf", "Shuf")):
    for size, sn in (("1h", "One"), ("10h", "Ten")):
        rr = [r for r in mech if r["condition"] == cond and r["size"] == size]
        assert len(rr) == 3
        put(f"Pm{cn}{sn}Ce", mean(r["selected_ce"] for r in rr), 1, 2, "nat", "prespecified_secondary", f"auxiliary-head cross-entropy at the selected checkpoint, {cond} {size}, mean of 3 seeds, 64 fixed training utterances; prereg/v2_amend_4.md 2.1")
        put(f"Pm{cn}{sn}Prior", mean(r["prior_ce"] for r in rr), 1, 2, "nat", "prespecified_secondary", f"class-prior baseline cross-entropy, same; prereg/v2_amend_4.md 2.1")
        put(f"Pm{cn}{sn}Acc", mean(r["selected_acc"] for r in rr), 1, 2, "accuracy", "prespecified_secondary", f"frame accuracy of the head, {cond} {size}, seed mean; prereg/v2_amend_4.md 2.1")
        put(f"Pm{cn}{sn}Maj", mean(r["majority_acc"] for r in rr), 1, 2, "accuracy", "prespecified_secondary", f"majority-class accuracy baseline, same; prereg/v2_amend_4.md 2.1")
NL = J("results/v2/phase5_pilot/newlr_select.json")
LR = J("results/v2/phase5_pilot/lr_search.json")
LM = J("results/v2/phase5_pilot/lambda_search.json")
n_std = len(LR["candidates"]["lr"])
n_lam = len(LM["runs"])
n_aux = n_lam + len(NL["candidates"]["aux"])
n_f0 = len(NL["candidates"]["f0"])
assert (n_std, n_aux, n_f0) == (4, 6, 3), (n_std, n_aux, n_f0)
put("PfTuneStd", n_std, 1, 0, "count", "desc", "development tuning runs that selected the backbone learning rate (standard, 1 h, seed 0); results/v2/phase5_pilot/lr_search.json; prereg/v2_amend_5.md 4")
put("PfTuneAux", n_aux, 1, 0, "count", "desc", "development tuning runs for the auxiliary head (3 lambda + 3 new-module learning rates); lambda_search.json + newlr_select.json; prereg/v2_amend_5.md 4")
put("PfTuneFz", n_f0, 1, 0, "count", "desc", "development tuning runs for the F0 adapter (3 new-module learning rates); newlr_select.json; prereg/v2_amend_5.md 4")
f0sel = [c for c in NL["candidates"]["f0"] if c["lr_new"] == NL["selected"]["f0"]["lr_new"]][0]
put("PfFzChanged", f0sel["mechanism"]["n_changed"], 1, 0, "count", "desc", "development utterances (of 64) whose greedy output changed when F0 was shuffled, selected F0-adapter learning rate; prereg/v2_amend_5.md 1.2")
put("PfFzRatio", f0sel["mechanism"]["adapter_to_hidden_ratio"], 100, 1, "%", "desc", "adapter contribution relative to the layer-0 hidden state, selected F0-adapter learning rate; prereg/v2_amend_5.md 1.2")
put("PfFzCerSel", f0sel["dev_cer"], 1, 2, "%", "desc", "development CER of the selected F0-adapter learning rate (pilot, 1 h, seed 0)")
f0low = min((c for c in NL["candidates"]["f0"] if not c["mechanism"]["passed"]), key=lambda c: c["dev_cer"])
put("PfFzCerLow", f0low["dev_cer"], 1, 2, "%", "desc", "lowest development CER among F0-adapter learning rates that failed the mechanism criterion")

import subprocess
head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
OUT.write_text(json.dumps({"command": "/usr/bin/python3 scripts/v2/v9p_coverage_values.py", "git_commit": head,
                           "note": "turn 157 사전 지정 분석 전수 대조: 원천 JSON 에서 다시 읽은 값(손으로 쓴 값 0)", **dict(sorted(V.items()))},
                          ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# 원고에서 쓰지 않는 값(JSON 에는 남김, 매크로는 만들지 않음): 표·문장이 범위 하나로 대신한다
UNUSED = {"PfKOneCNoisy", "PfKThreeCNoisy", "PfKThreeSNoisy", "PfKTwoCNoisy", "PfKTwoSNoisy", "PmShufTenAcc", "PmShufTenMaj",
          "PqBndTotLarge", "PqBndTotTurbo", "PqKeptFzP", "PqSatShareTurbo"}
L = [l for l in SPEC.read_text(encoding="utf-8").splitlines() if not (l.split("\t")[0] in UNUSED and l.split("\t")[1] == SRC)]
have = {l.split("\t")[0] for l in L} | UNUSED
add = []
for k in sorted(V):
    if k in have:
        continue
    scale, dec, sign, unit, status, d = META[k]
    add.append("\t".join([k, SRC, k, str(scale), str(dec), sign, unit, status, d]))
SPEC.write_text("\n".join(L + add) + "\n", encoding="utf-8")
print("values", len(V), "spec rows added", len(add))
