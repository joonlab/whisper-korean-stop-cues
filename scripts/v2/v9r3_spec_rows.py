"""turn 156: amend_3 의 사전 지정 기술 점검(가산성·이음매·Zeroth 층·평음/격음 항목만)을 원고 매크로로 더한다(멱등).
원천: results/v2/phase3/cue_weights.json models.<i>.descriptive.subsets.<check> (phase3_analyze.py --split confirm, 6a190b1).
usage: python3 scripts/v2/v9r3_spec_rows.py
"""
from pathlib import Path
S = Path(__file__).resolve().parents[2] / "scripts/v2/v8_numbers_spec.tsv"
L = S.read_text(encoding="utf-8").splitlines()
have = {l.split("\t")[0] for l in L}
SRC = "results/v2/phase3/cue_weights.json"
models = [("Small", 0, "whisper-small"), ("Large", 1, "whisper-large-v3"), ("Turbo", 2, "whisper-large-v3-turbo")]
checks = [("Ix", "interaction_vot_x_f0", "main-effect w_F0 of the model with a VOT x F0 interaction"),
          ("Seam", "seam_short_covariate", "w_F0 with the shortening-seam spectral distance as covariate"),
          ("Zo", "zeroth_only_speaker_cluster", "w_F0 on Zeroth items only, speaker-cluster bootstrap"),
          ("LenOnly", "lenis_items_only", "w_F0 on items with a lenis original"),
          ("AspOnly", "aspirated_items_only", "w_F0 on items with an aspirated original")]
add = []
for pre, key, d in checks:
    for mn, i, mk in models:
        base = f"models.{i}.descriptive.subsets.{key}"
        for suf, k in (("W", "w_f0"), ("Lo", "w_f0_ci.0"), ("Hi", "w_f0_ci.1")):
            m = f"Am{pre}{suf}{mn}"
            if m not in have:
                add.append("\t".join([m, SRC, f"{base}.{k}", "1", "2", "", "weight", "desc", f"{'' if suf == 'W' else ('lower ' if suf == 'Lo' else 'upper ') + '95% item-bootstrap CI of '}{d}; {mk}; prespecified descriptive check (prereg/v2_amend_3.md 2)"]))
    if pre == "Ix":
        for mn, i, mk in models:
            for suf, k in (("B", "beta.vot_x_f0"), ("BLo", "vot_x_f0_ci.0"), ("BHi", "vot_x_f0_ci.1")):
                m = f"AmIx{suf}{mn}"
                if m not in have:
                    add.append("\t".join([m, SRC, f"models.{i}.descriptive.subsets.interaction_vot_x_f0.{k}", "1", "3", "", "log-odds", "desc", f"VOT x F0 interaction coefficient{' CI' if suf != 'B' else ''} (per SD x SD); {mk}; prespecified descriptive check"]))
S.write_text("\n".join(L + add) + "\n", encoding="utf-8")
print("added", len(add))
