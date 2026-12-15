#!/usr/bin/env python3
"""v9_spec_rows.py — turn 154: V9 수정용 매크로 행을 scripts/v2/v8_numbers_spec.tsv 에 더한다(이미 있으면 바꾸지 않음).
R-2: FtWfDiffOneH 자릿수 3→4, 부호 표시.
usage: python3 scripts/v2/v9_spec_rows.py
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
S = os.path.join(ROOT, "scripts/v2/v8_numbers_spec.tsv")
lines = open(S, encoding="utf-8").read().splitlines()
have = {l.split("\t")[0] for l in lines}
for i, l in enumerate(lines):
    c = l.split("\t")
    if c[0] == "FtWfDiffOneH":
        c[4], c[5] = "4", "sign"
        lines[i] = "\t".join(c)
rows = []


def add(m, src, key, scale, dec, sign, unit, status, defn):
    if m not in have:
        rows.append("\t".join([m, src, key, str(scale), str(dec), sign, unit, status, defn]))


P3 = "results/v2/stats/v9_posthoc_rq3.json"
P2 = "results/v2/stats/v9_posthoc_rq2.json"
P4 = "results/v2/stats/v9_posthoc_rq4.json"
RV = "results/v2/stats/v9_review_values.json"
models = [("Small", "whisper-small"), ("Large", "whisper-large-v3"), ("Turbo", "whisper-large-v3-turbo")]
var = [("PhDropOne", "A1a_drop_25ms.models", "25 ms VOT step dropped"),
       ("PhDropTwo", "A1b_drop_25_100ms.models", "25 and 100 ms VOT steps dropped"),
       ("PhScaleAuto", "A2_scale.A2a_autovot.models", "VOT scale SD from AutoVOT"),
       ("PhScaleStops", "A2_scale.A2b_landmark_stops_only.models", "VOT scale SD from main measurer, stops only"),
       ("PhScaleAutoStops", "A2_scale.A2c_autovot_stops_only.models", "VOT scale SD from AutoVOT, stops only")]
for pre, base, d in var:
    for mn, mk in models:
        add(pre + "W" + mn, P3, f"{base}.{mk}.w_f0", 1, 2, "", "weight", "post_hoc", f"post hoc w_F0 ({d}); {mk}; item bootstrap B=2000; plan caea4a2")
        add(pre + "Lo" + mn, P3, f"{base}.{mk}.w_f0_ci.0", 1, 2, "", "weight", "post_hoc", f"lower 95% CI of post hoc w_F0 ({d}); {mk}")
        add(pre + "Hi" + mn, P3, f"{base}.{mk}.w_f0_ci.1", 1, 2, "", "weight", "post_hoc", f"upper 95% CI of post hoc w_F0 ({d}); {mk}")
add("PhDropOneN", P3, "A1a_drop_25ms.models.whisper-small.n_stimuli", 1, 0, "", "count", "post_hoc", "stimuli per model after dropping the 25 ms step")
add("PhDropTwoN", P3, "A1b_drop_25_100ms.models.whisper-small.n_stimuli", 1, 0, "", "count", "post_hoc", "stimuli per model after dropping the 25 and 100 ms steps")
for pre, k in [("PhScaleAuto", "A2a_autovot"), ("PhScaleStops", "A2b_landmark_stops_only"), ("PhScaleAutoStops", "A2c_autovot_stops_only")]:
    add(pre + "SD", P3, f"A2_scale.{k}.pooled_within_sd_ms", 1, 1, "", "ms", "post_hoc", f"pooled within-category VOT SD of post-pausal word-initial lenis/aspirated tokens ({k})")
    add(pre + "Ideal", P3, f"A2_scale.{k}.w_ideal", 1, 2, "", "weight", "post_hoc", f"ideal-observer w_F0 under the alternative VOT scale ({k}); descriptive")
add("PhStopsLenisN", P3, "A2_scale.A2b_landmark_stops_only.n_lenis", 1, 0, "", "count", "post_hoc", "lenis stop tokens (affricates removed) for the scale SD")
add("PhStopsAspN", P3, "A2_scale.A2b_landmark_stops_only.n_aspirated", 1, 0, "", "count", "post_hoc", "aspirated stop tokens (affricates removed) for the scale SD")
add("VotScaleSD", "results/v2/prereg_scale/natural_scale.json", "scale_units.VOT_ms_per_unit", 1, 1, "", "ms", "desc",
    "pre-registered VOT scale: pooled within-category SD, dev+train post-pausal word-initial lenis/aspirated onsets (stops and affricates)")
add("FzScaleSD", "results/v2/prereg_scale/natural_scale.json", "scale_units.F0_st_per_unit", 1, 2, "", "st", "desc", "pre-registered F0 scale: pooled within-category SD in semitones, same tokens")
add("ScaleLenisN", P3, "A2_scale_check_main.n_lenis", 1, 0, "", "count", "desc", "lenis tokens behind the pre-registered scale")
add("ScaleAspN", P3, "A2_scale_check_main.n_aspirated", 1, 0, "", "count", "desc", "aspirated tokens behind the pre-registered scale")
for nm, k in [("RqTwoSerNewFullStrong", "A3.g38f.new"), ("RqTwoSerNetFullStrong", "A3.g38f.net_change"),
              ("RqTwoSerFixedFullCheap", "A3.g35fl.fixed"), ("RqTwoSerNewFullCheap", "A3.g35fl.new"), ("RqTwoSerNetFullCheap", "A3.g35fl.net_change"),
              ("RqTwoNumPropN", "A3.kiwi_g38f.n_by_class.e_num_prop"), ("RqTwoNumPropFixed", "A3.kiwi_g38f.fixed_by_class.e_num_prop"),
              ("RqTwoParticleN", "A3.kiwi_g38f.n_by_class.c_particle"), ("RqTwoUnclassN", "A3.kiwi_g38f.unclassified_as_word_or_nonword")]:
    add(nm, P2, k, 1, 0, "", "count", "post_hoc", "A3 re-expression of full-correction series confusions (fixed/new/net, Kiwi classes), 4 test layers; plan caea4a2")
for nm, k in [("AFourAuxStd", "A4.aux_vs_std.mean_pooled"), ("AFourFzStd", "A4.f0_vs_std.mean_pooled"),
              ("AFourSeedStd", "A4.same_condition_seed_pairs.std.mean"), ("AFourSeedAux", "A4.same_condition_seed_pairs.aux.mean"),
              ("AFourSeedFz", "A4.same_condition_seed_pairs.f0.mean")]:
    add(nm, P4, k, 100, 1, "", "%", "post_hoc", "A4 share of test utterance-layers (839 x 2) whose normalized transcripts differ between two runs; 10 h; plan caea4a2")
for nm, k, sc, dec, unit in [("FtSeenUtts", "utts_seen_at_selected", 1, 0, "count"), ("FtTrainUtts", "n_train_utts_10h", 1, 0, "count"),
                             ("FtSeenShare", "share_seen_at_selected", 100, 1, "%"), ("FtEffBatch", "eff_batch", 1, 0, "count"),
                             ("FtMaxSteps", "max_steps", 1, 0, "count"), ("FtSelStep", "selected_step", 1, 0, "count")]:
    add(nm, P4, "training_exposure_desc." + k, sc, dec, "", unit, "desc", "training exposure of the 10 h runs (effective batch x steps / subset utterances); 12 runs checked")
for c, cc in [("KOneC", "K1c"), ("KTwoC", "K2c")]:
    for j, w in enumerate(("One", "Two", "Three")):
        add(f"Seed{c}{w}", P4, f"seedwise_prereg_6_3.contrasts.{cc}.seed_rel_reduction.{j}", 100, 1, "sign", "%", "desc",
            f"seed-wise relative reduction of the coda rate, {cc}, seed {j} (prereg/v2_phase4.md 6.3 reporting)")
add("WhisperKoHours", RV, "cited.whisper_korean_asr_hours", 1, 0, "", "hours", "desc", "cited value: Korean ASR hours in Whisper's original training data (Radford et al. 2023, App. E Fig. 11)")
add("AHundredPrice", RV, "a100_price.usd_per_hour", 1, 2, "", "USD/h", "desc", "on-demand hourly price of a2-ultragpu-1g (one A100 80GB), Google Cloud, checked 2026-11-27 (ref/pricing.md)")
add("ZeroShotSerRate", RV, "t24_series_rate.zeroshot_pooled", 100, 3, "", "%", "desc", "series confusions per opportunity, zero-shot whisper-small, test clean+babble")
add("FtMinSerRate", RV, "t24_series_rate.finetuned_min_pooled", 100, 3, "", "%", "desc", "lowest series-confusion rate among the 8 fine-tuned conditions (4 arms x 2 sizes), test clean+babble")
add("MedFortisFzZ", RV, "p9_medial_f0.fortis_mean_z", 1, 2, "", "z", "desc", "mean onset F0 (speaker z) of word-medial fortis tokens, dev+train")
add("MedLenisFzZ", RV, "p9_medial_f0.lenis_mean_z", 1, 2, "", "z", "desc", "mean onset F0 (speaker z) of word-medial lenis tokens, dev+train")
add("FreeOtherLoTwentyFive", RV, "p3_free_other_25ms.min", 100, 0, "", "%", "desc", "lowest per-cell share of other outputs at the 25 ms step (3 models x 5 F0 cells)")
add("FreeOtherHiTwentyFive", RV, "p3_free_other_25ms.max", 100, 0, "", "%", "desc", "highest per-cell share of other outputs at the 25 ms step")
add("AgreeLoaLo", "results/v2/phase2/agreement.json", "bland_altman.loa_lo_ms", 1, 1, "", "ms", "desc", "lower 95% limit of agreement, AutoVOT minus main measurer, dev+train")
add("AgreeLoaHi", "results/v2/phase2/agreement.json", "bland_altman.loa_hi_ms", 1, 1, "", "ms", "desc", "upper 95% limit of agreement, dev+train")
add("AgreeBias", "results/v2/phase2/agreement.json", "bland_altman.bias_ms", 1, 1, "", "ms", "desc", "mean difference AutoVOT minus main measurer, dev+train")
add("ReviewPlanCommit", RV, "posthoc_v9_plan.commit", "", 0, "", "commit", "desc", "commit of the post hoc plan for the review checks (reports/v9_posthoc_plan.md)")
add("ReviewPlanDate", RV, "posthoc_v9_plan.date", "", 0, "", "date", "desc", "commit date of that plan")
TG = "results/v2/stats/old_e_tail_guard.json"
add("TailRestCheapClean", TG, "by_llm.g35fl.layers.wl3_clean.C2_AM1.target_rest", 1, 0, "", "count", "", "net character edits in the rest of the tail utterances, cheaper corrector, large-v3 clean test")
add("TailOutsideCheapClean", TG, "by_llm.g35fl.layers.wl3_clean.C2_AM1.outside_target", 1, 0, "sign", "count", "", "net character edits gained outside the tail utterances, cheaper corrector, large-v3 clean test")
open(S, "w", encoding="utf-8").write("\n".join(lines + rows) + "\n")
print(f"added {len(rows)} rows; total {len(lines) + len(rows) - 1}")
