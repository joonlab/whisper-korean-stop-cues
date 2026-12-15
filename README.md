# Is Explicit Phonetic Knowledge Worth It for Whisper?

Code, stored outputs, and analysis plans for the paper

> Joon Park and Geonhwi Hwang. *Is Explicit Phonetic Knowledge Worth It for Whisper? Cue Weighting and Knowledge Injection for the Korean Lenis–Aspirated–Fortis Contrast.* arXiv:XXXX.XXXXX (2026).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25226881.svg)](https://doi.org/10.5281/zenodo.25226881)

Archived release: https://doi.org/10.5281/zenodo.25226881 (all versions: https://doi.org/10.5281/zenodo.25226880).

The paper source is in `paper/` (XeLaTeX; figures in `figures/v2/`).

## Rebuild the numbers, tables, and figures

Every number in the paper is a macro in `paper/numbers_v2.tex`, generated from the JSON files in `results/` by
`scripts/v2/v8_numbers.py` with the specification `scripts/v2/v8_numbers_spec.tsv`; `paper/claims_v2.csv` gives the source file,
key, status, and definition of each macro. Tables come from `scripts/v2/v8_tables.py` and figures from `scripts/v2/v7_fig_F*.py`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
bash reproduce.sh .venv/bin/python
```

`reproduce.sh` reruns the table and figure scripts on the stored outputs and checks all number macros against their sources.
It does not rerun recognition, LLM correction, or fine-tuning. Afterwards, `git status` should show changes only in the
metadata of regenerated files (PDF timestamps, `git_commit`, `created`); the tables and `numbers_v2.tex` are byte-identical.

Tested on macOS 26.5 (arm64), Python 3.12.10, matplotlib 3.11.2, numpy 2.5.4, poppler 25.11.

## Pre-registration

The analysis plans are in `prereg/` (acoustic test analysis, RQ3, RQ4, and five amendments); the post hoc plans are
`reports/phase5_plan.md` and `reports/v9_posthoc_plan.md`; deviations are listed in `reports/prereg_deviations.md`.
The paper cites the first commit of each plan (Table 4, Appendix A). This repository does not carry the original git history,
so `HASHES.md` maps each cited commit to the plan document as it was at that commit (`prereg_at_commit/<commit>/`) and its SHA-256.

## Contents

| Path | What |
|---|---|
| `scripts/v2/` | analysis, measurement, training, and generation scripts |
| `results/v2/` | stored outputs needed to rebuild the paper: aggregated statistics, RQ3 forced-choice scores and stimulus list (`phase3/stimuli_manifest.csv`), acoustic measurements (`phase2/`), fine-tuning metrics per run |
| `prereg/`, `prereg_at_commit/`, `HASHES.md` | analysis plans and their commits |
| `paper/`, `figures/v2/` | paper source and figures |
| `requirements.lock.txt` | Python environment |

Model revisions and tool versions are listed in Appendix F of the paper (`openai/whisper-small` at revision `973afd2`,
mlx-whisper 0.4.3, Montreal Forced Aligner 3.4.5, Parselmouth 0.4.7, AutoVOT 0.94.1, PyTorch 2.14.1, Transformers 5.24.1).

Not included: corpus audio (download Zeroth-Korean from https://www.openslr.org/40/ and FLEURS from
https://huggingface.co/datasets/google/fleurs), raw LLM request logs, caches, and fine-tuning checkpoints.

## License

Code: MIT (`LICENSE`). Derived data: CC BY 4.0, as the source corpora (`LICENSE-DATA.md`).

## Citation

See `CITATION.cff`.
