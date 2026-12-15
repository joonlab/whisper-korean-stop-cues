#!/usr/bin/env python3
"""v8_tables.py — 원고 표(paper/tables_v2/*.tex)와 표 칸 매크로 spec(scripts/v2/v8_numbers_spec_tables.tsv)을 만든다.

- 표 칸의 수는 모두 매크로다. 이 스크립트는 «어느 JSON 의 어느 키를 어떤 자릿수로» 만 정하고, 값은 v8_numbers.py 가 꺼낸다.
- 순서: v8_tables.py → v8_numbers.py (v8_build.sh 1b 단계가 이 순서로 부른다. v8_numbers.py 는 두 spec 을 합쳐 읽는다).
usage: python3 scripts/v2/v8_tables.py
"""
import csv, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SPEC = os.path.join(ROOT, "scripts/v2/v8_numbers_spec_tables.tsv")
OUT = os.path.join(ROOT, "paper/tables_v2")
S = "results/v2/stats/"
ROWS = []


def m(macro, source, key, scale, dec, sign, unit, status, definition):
    ROWS.append([macro, source, key, str(scale), str(dec), sign, unit, status, definition])
    return "\\" + macro


LAYERS = [("WlThreeClean", "wl3|clean", "large-v3", "clean"), ("WlThreeNoisy", "wl3|noisy", "large-v3", "babble"),
          ("WlThreeTurboClean", "wl3t|clean", "large-v3-turbo", "clean"), ("WlThreeTurboNoisy", "wl3t|noisy", "large-v3-turbo", "babble")]


# ---------------------------------------------------------------- T1 RQ1
def t1():
    lines = []
    for mm, l, eng, noise in LAYERS:
        k = f"rq1.{l}|test"
        lo = m(f"TabOneShareLo{mm}", S + "rq1_rq2_cluster_ci.json", f"{k}.share_of_char_errors.ci95.0", 100, 2, "", "%", "",
               f"lower 95% CI of series-confusion share of character errors, {eng} {noise} test, 280 clusters")
        olo = m(f"TabOneOppLo{mm}", S + "rq1_rq2_cluster_ci.json", f"{k}.per_opportunity_spelling.ci95.0", 100, 2, "", "%", "",
                f"lower 95% CI of confusions per spelling-based opportunity, {eng} {noise} test")
        ohi = m(f"TabOneOppHi{mm}", S + "rq1_rq2_cluster_ci.json", f"{k}.per_opportunity_spelling.ci95.1", 100, 2, "", "%", "",
                f"upper 95% CI of confusions per spelling-based opportunity, {eng} {noise} test")
        lines.append(f"{eng} & {noise} & \\RqOneConfN{mm}{{}} / \\RqOneCharErrN{mm} & \\RqOneShare{mm}{{}} [{lo}, \\RqOneShareHi{mm}] & "
                     f"\\RqOneOpp{mm}{{}} [{olo}, {ohi}] & \\RqOneCodaSub{mm} & \\RqOneCeiling{mm} \\\\")
    body = "\n".join(lines)
    return r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrr}
\toprule
Engine & Audio & Confusions / errors & Share (\%) & Per opportunity (\%) & Coda subst.\ (\%) & Ceiling (pp) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Lenis--aspirated--fortis series confusions in Whisper output on the test set (\ZerothTestUtts{} Zeroth-Korean and \FleursTestUtts{} FLEURS utterances per layer). A series confusion is an onset replaced by another member of the same series with the vowel unchanged. Share: confusions divided by all character edits of the CER alignment. Per opportunity: confusions divided by reference onsets of the series. Coda subst.: coda substitutions (both sides have a coda with a different representative sound) as a share of character edits. Ceiling: CER reduction if every series confusion were corrected. Brackets: 95\% CIs over \ClusterN{} clusters. Status: secondary, except coda substitutions (post hoc).} % num-ok: 95% is the CI level
\label{tab:rq1}
\end{table*}
"""


# ---------------------------------------------------------------- T2 RQ2
def t2():
    cols = {}
    for llm, tag, name in (("g38f", "Strong", "stronger"), ("g35fl", "Cheap", "cheaper")):
        c = lambda cond, key: m(f"TabTwoCer{cond}{tag}", S + "old_c_cheap_router.json", f"by_llm.{llm}.cer.{key}", 100, 2, "", "%", "",
                                 f"test CER pooled over 4 layers, {cond} condition, {name} corrector")
        cost = lambda cond, key, part: m(f"TabTwoCost{cond}{part.capitalize()}{tag}", S + "old_b_jev_cost.json",
                                          f"pooled_4_layers.{llm}/{key}.{part}_usd", 1, 2, "", "USD", "",
                                          f"{part} cost in USD for the pooled test utterance-layers, {cond}, {name} corrector")
        rnd = m(f"TabTwoCerRandRate{tag}", S + "old_a_costmatched.json", f"by_llm.{llm}.pooled.E_cer_random_callrate_matched_EC3", 100, 2, "", "%", "",
                f"expected CER of random routing at the call rate of rule-plus-judge routing, {name} corrector")
        rcm = m(f"TabTwoCerRandCost{tag}", S + "old_a_costmatched.json", f"by_llm.{llm}.pooled.E_cer_random_costmatched", 100, 2, "", "%", "",
                f"expected CER of random routing that spends the total cost of rule-plus-judge routing on corrections (capped at full correction), {name} corrector")
        tot = m(f"TabTwoCostRuleJudgeTotal{tag}", S + "old_b_jev_cost.json", f"pooled_4_layers.{llm}/C6_route_ling_jev.total_usd", 1, 2, "", "USD", "",
                f"total (corrector + judge) cost in USD of rule-plus-judge routing, {name} corrector")
        c0 = m(f"TabTwoCerNone{tag}", S + "old_c_cheap_router.json", f"by_llm.{llm}.cer.C0", 100, 2, "", "%", "", "test CER of uncorrected output, pooled")
        cols[tag] = [
            (c0, "--", "--"),
            (c("Full", "C2"), cost("Full", "C2_llm_all", "gemini"), "--"),
            (rnd, cost("Rand", "C3_route_random", "gemini"), "--"),
            (rcm, tot, "--"),
            (c("Logprob", "C4"), cost("Logprob", "C4_route_logprob", "gemini"), "--"),
            (c("Judge", "C5"), cost("Judge", "C5_route_jev", "gemini"), cost("Judge", "C5_route_jev", "jev")),
            (c("RuleJudge", "C6"), cost("RuleJudge", "C6_route_ling_jev", "gemini"), cost("RuleJudge", "C6_route_ling_jev", "jev")),
        ]
    m("TabTwoNUtts", S + "old_b_jev_cost.json", "pooled_4_layers.g38f/C2_llm_all.n_utts", 1, 0, "", "count", "", "utterance-layers in the pooled test set (839 utterances x 4 layers)")
    m("TabTwoCallRate", S + "old_c_cheap_router.json", "by_llm.g38f.call_rate.C6", 100, 1, "", "%", "",
      "share of utterance-layers sent to the corrector by each routing condition (same for all routed conditions), pooled")
    labels = ["No correction", "Full correction", "Random, same call rate", "Random, same total cost",
              "Log-prob routing", "Judge routing", "Rule-plus-judge routing"]
    out = []
    for i, lab in enumerate(labels):
        s, ch = cols["Strong"][i], cols["Cheap"][i]
        out.append(f"{lab} & {s[0]} & {s[1]} & {s[2]} & {ch[0]} & {ch[1]} & {ch[2]} \\\\")
    return r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Stronger corrector (\texttt{\ModelStrong})} & \multicolumn{3}{c}{Cheaper corrector (\texttt{\ModelCheap})} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Condition & CER (\%) & Corrector & Judge & CER (\%) & Corrector & Judge \\
\midrule
""" + "\n".join(out) + r"""
\bottomrule
\end{tabular}
\caption{Text-only correction experiment: test CER and API cost pooled over the four layers (\TabTwoNUtts{} utterance-layers). Costs are in USD. Routed conditions send \TabTwoCallRate\% of utterance-layers to the corrector. The random-routing rows give expected CER; the cost of the same-call-rate row is that of one random run, and the same-cost row spends the total cost of rule-plus-judge routing on randomly chosen corrections, capped at correcting every utterance, and its cost column shows that total. Status: post hoc for the random-routing and log-prob comparisons, descriptive for the other values.}
\label{tab:rq2}
\end{table*}
"""


# ---------------------------------------------------------------- T3 RQ3
def t3():
    lines = []
    for tag, name in (("Small", "whisper-small"), ("Large", "whisper-large-v3"), ("Turbo", "whisper-large-v3-turbo")):
        k = f"models.{name}"
        def x(field, key, dec=2, desc=""):
            return m(f"TabThree{field}{tag}", S + "rq3_summary.json", f"{k}.{key}", 1, dec, "", "coef", "", f"{desc}, {name}, confirmation set, linear mixed model with item intercepts on log-odds L")
        vot = x("Vot", "vot_coef", desc="standardized VOT coefficient")
        vlo = x("VotLo", "vot_ci.0", desc="lower 95% CI of VOT coefficient")
        vhi = x("VotHi", "vot_ci.1", desc="upper 95% CI of VOT coefficient")
        f0 = x("Fz", "f0_coef", desc="standardized F0 coefficient")
        flo = x("FzLo", "f0_ci.0", desc="lower 95% CI of F0 coefficient")
        fhi = x("FzHi", "f0_ci.1", desc="upper 95% CI of F0 coefficient")
        lines.append(f"{name.replace('whisper-', '')} & {vot}{{}} [{vlo}, {vhi}] & {f0}{{}} [{flo}, {fhi}] & \\WfZero{tag}{{}} [\\WfZeroLo{tag}, \\WfZeroHi{tag}] & \\WfZeroHolm{tag} \\\\")
    lines.append("Ideal observer of productions & -- & -- & \\WfZeroIdeal & -- \\\\")
    return r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrr}
\toprule
Model & $\beta_{\mathrm{VOT}}$ & $\beta_{\mathrm{F0}}$ & $w_{\mathrm{F0}}$ & Holm $p$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Cue weights of pretrained Whisper models for the lenis--aspirated choice (\RqThreeItems{} source items, \RqThreeStimuli{} stimuli per model). Coefficients are in log-odds per natural standard deviation of each cue, from a linear mixed model with item intercepts fitted to the forced-choice log-odds of the aspirated over the lenis spelling; $w_{\mathrm{F0}} = |\beta_{\mathrm{F0}}| / (|\beta_{\mathrm{VOT}}| + |\beta_{\mathrm{F0}}|)$. Holm $p$: one-sided item-bootstrap $p$ for $w_{\mathrm{F0}} > 0.5$, computed as $(k+1)/(B+1)$ with $B = 2{,}000$ resamples of the source items and adjusted over the three models; all three values are the smallest attainable after adjustment. Brackets: 95\% item-bootstrap CIs. Status: confirmatory; the ideal-observer row is a descriptive baseline that was not tested.} % num-ok: 0.5 is the tested threshold, 95% the CI level, B = 2,000 the pre-specified resample count, (k+1)/(B+1) the p formula
\label{tab:rq3}
\end{table*}
"""


# ---------------------------------------------------------------- T4 (appendix) decoding settings by layer
def t4():
    L = [("WlThreeClean", "wl3_clean", "large-v3, clean"), ("WlThreeNoisy", "wl3_noisy", "large-v3, babble"),
         ("WlThreeTurboClean", "wl3t_clean", "large-v3-turbo, clean"), ("WlThreeTurboNoisy", "wl3t_noisy", "large-v3-turbo, babble")]
    lines = []
    for mm, key, lab in L:
        cells = []
        for tag, sk in (("DecOne", "D1"), ("DecTwo", "D2_a1_p400")):
            base = f"settings.{sk}.by_layer.{key}.gain_minus_B_t0_gain"
            d = m(f"TabFour{tag}{mm}", S + "old_g_decoding.json", f"{base}.delta", 100, 2, "sign", "pp", "", f"change in gain of full correction (cheaper corrector) vs original decoding, {lab}, {tag}")
            lo = m(f"TabFour{tag}Lo{mm}", S + "old_g_decoding.json", f"{base}.ci95.0", 100, 2, "sign", "pp", "", f"lower 95% CI, {lab}, {tag}")
            hi = m(f"TabFour{tag}Hi{mm}", S + "old_g_decoding.json", f"{base}.ci95.1", 100, 2, "sign", "pp", "", f"upper 95% CI, {lab}, {tag}")
            cells.append(f"{d}{{}} [{lo}, {hi}]")
        lines.append(f"{lab} & {cells[0]} & {cells[1]} \\\\")
    lines.append("Pooled & \\DecOneGainDiff{} [\\DecOneGainLo, \\DecOneGainHi] & \\DecTwoGainDiff{} [\\DecTwoGainLo, \\DecTwoGainHi] \\\\")
    return r"""\begin{table*}[t]
\centering\small
% (table* : wide enough for the CI columns)
\begin{tabular}{lrr}
\toprule
Layer & Library default & VAD trim \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Change in the CER gain of full correction with the cheaper corrector when the test set is re-decoded, relative to the original greedy decoding (percentage points; positive values mean a larger gain). Brackets: 95\% CIs over 280 clusters. No equivalence test was run. Status: post hoc.} % num-ok: CI level and cluster count (same as main text)
\label{tab:decoding}
\end{table*}
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("t1_rq1.tex", t1), ("t2_rq2.tex", t2), ("t3_rq3.tex", t3), ("t4_decoding.tex", t4)):
        open(os.path.join(OUT, name), "w", encoding="utf-8").write("% generated table; numbers are macros from numbers_v2.tex. Do not edit by hand.\n" + fn())
    with open(SPEC, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["macro", "source", "key", "scale", "decimals", "sign", "unit", "status", "definition"])
        w.writerows(ROWS)
    print(f"tables 3, table macros {len(ROWS)} → scripts/v2/v8_numbers_spec_tables.tsv")


if __name__ == "__main__":
    main()
