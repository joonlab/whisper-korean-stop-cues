#!/usr/bin/env python3
"""v9_refs_patch.py — turn 154: 검수 1라운드에 따른 참고문헌 장부·bib 수정(멱등).

- W-6 hwang2026causal: read_level=fulltext, claim_used·evidence 를 원문 발췌로(PDF 재다운로드 2026-11-30, 555,838 B, 17쪽).
- P-11 silva2006acoustic: 화자 수(36)는 원문 위치를 확인하지 못했으므로 원고에서 뺐다는 note.
- T-28 ghahremani2014pitch: Crossref·Semantic Scholar·OpenAlex 로 확인(2026-11-30). 초록 수준 인용.
usage: python3 scripts/v2/v9_refs_patch.py
"""
import csv, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LED = os.path.join(ROOT, "paper/refs_verified.csv")
BIB = os.path.join(ROOT, "paper/refs.bib")

rows = list(csv.DictReader(open(LED, encoding="utf-8")))
cols = list(rows[0].keys())
by = {r["key"]: r for r in rows}

h = by["hwang2026causal"]
h["read_level"] = "fulltext"
h["claim_used"] = ("Passive Helmholtz-resonator earplugs: the cavity volume is a fixed budget set by a causality sum rule; "
                   "attenuation inside the speech band is priced with an articulation-weighted speech cost; a strictly speech-transparent "
                   "design leaves almost no protection against a short blast because hazard and speech spectra overlap")
h["claim_support_api"] = h["claim_support_api"] or "not_checked"
h["evidence"] = ("p.3 eq. (5): 'Bad [dB ms] = 0.125 × (V /S) [mm]'; p.8: 'For W = [300 Hz, 3400 Hz] and the 0.3 ms blast, "
                 "R∞ = 0.70 dB unweighted and 0.51 dB A-weighted'; p.8: 'Allowing even 1 dB of speech cost releases 1.33 dB.'")
if "turn 154" not in h["note"]:
    h["note"] = (h["note"] + " | turn 154 (W-6): full text re-downloaded from https://arxiv.org/pdf/2609.22395v1 on 2026-11-30 "
                 "(HTTP 200, 555,838 B, 17 pp, pdftotext -layout); evidence quotes are from that file; see reports/decisions.md D-V8-1").strip(" |")

s = by["silva2006acoustic"]
if "turn 154" not in s["note"]:
    s["note"] = (s["note"] + " | turn 154 (P-11): the speaker count is not in the abstract evidence and its page in the article was not "
                 "checked, so the manuscript no longer states it").strip(" |")

if "ghahremani2014pitch" not in by:
    g = {c: "" for c in cols}
    g.update({
        "key": "ghahremani2014pitch", "doi_or_url": "https://doi.org/10.1109/ICASSP.2014.6854049",
        "source_api": "Crossref; Semantic Scholar; OpenAlex", "status": "verified", "checked_at": "2026-11-30",
        "title": "A pitch extraction algorithm tuned for automatic speech recognition",
        "authors": "Ghahremani Pegah; BabaAli Bagher; Povey Daniel; Riedhammer Korbinian; Trmal Jan; Khudanpur Sanjeev",
        "year": "2014", "venue": "ICASSP 2014, pp. 2494-2498",
        "published_version": "2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2494-2498, doi:10.1109/ICASSP.2014.6854049",
        "read_level": "abstract",
        "claim_used": "pitch and probability-of-voicing features for ASR; large gains on tonal languages and substantial gains on non-tonal languages",
        "claim_support_api": "yes",
        "evidence": ("OpenAlex W2085628288 abstract: 'we present an algorithm that produces pitch and probability-of-voicing estimates for use "
                     "as features in automatic speech recognition systems. These features give large performance improvements on tonal "
                     "languages for ASR systems, and even substantial improvements for non-tonal languages.'"),
        "note": "turn 154 (T-28): Crossref /works/10.1109/ICASSP.2014.6854049 (6 authors, 2014-05, pp. 2494-2498); Semantic Scholar paperId 080644c599b813b920053a760d744d8abd615250 (abstract elided by publisher); OpenAlex W2085628288 (abstract inverted index)",
    })
    rows.append(g)

if "millet2022self" not in by:  # turn 155 (T2-7): 2라운드 ① 이 든 문헌, Crossref·OpenAlex 로 확인
    g = {c: "" for c in cols}
    g.update({
        "key": "millet2022self", "doi_or_url": "https://doi.org/10.18653/v1/2022.acl-long.523",
        "source_api": "Crossref; OpenAlex", "status": "verified", "checked_at": "2026-11-30",
        "title": "Do self-supervised speech models develop human-like perception biases?",
        "authors": "Millet Juliette; Dunbar Ewan", "year": "2022", "venue": "ACL 2022 (Volume 1: Long Papers)",
        "published_version": "Proceedings of the 60th Annual Meeting of the ACL (Volume 1: Long Papers), doi:10.18653/v1/2022.acl-long.523",
        "read_level": "abstract",
        "claim_used": "compares representational spaces of self-supervised speech models (wav2vec, HuBERT, CPC) with perceptual spaces of French- and English-speaking listeners",
        "claim_support_api": "yes",
        "evidence": ("OpenAlex abstract: 'We examine the representational spaces of three kinds of state of the art self-supervised models: "
                     "wav2vec, HuBERT and contrastive predictive coding (CPC), and compare them with the perceptual spaces of French-speaking "
                     "and English-speaking human listeners'"),
        "note": "turn 155 (T2-7): Crossref query match (2 authors, 2022, ACL long); OpenAlex abstract inverted index",
    })
    rows.append(g)

w = csv.DictWriter(open(LED, "w", encoding="utf-8", newline=""), fieldnames=cols)
w.writeheader()
w.writerows(rows)

bib = open(BIB, encoding="utf-8").read()
if "ghahremani2014pitch" not in bib:
    bib = bib.rstrip() + """

@inproceedings{ghahremani2014pitch,
  title = {{A pitch extraction algorithm tuned for automatic speech recognition}},
  author = {Ghahremani, Pegah and BabaAli, Bagher and Povey, Daniel and Riedhammer, Korbinian and Trmal, Jan and Khudanpur, Sanjeev},
  year = {2014},
  booktitle = {2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages = {2494--2498},
  doi = {10.1109/ICASSP.2014.6854049}
}
"""
    open(BIB, "w", encoding="utf-8").write(bib)
bib = open(BIB, encoding="utf-8").read()
if "millet2022self" not in bib:
    bib = bib.rstrip() + """

@inproceedings{millet2022self,
  title = {{Do self-supervised speech models develop human-like perception biases?}},
  author = {Millet, Juliette and Dunbar, Ewan},
  year = {2022},
  booktitle = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2022.acl-long.523}
}
"""
    open(BIB, "w", encoding="utf-8").write(bib)
print("ledger rows", len(rows))
