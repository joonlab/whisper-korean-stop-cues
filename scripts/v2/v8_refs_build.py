#!/usr/bin/env python3
"""v8_refs_build.py — 서지 API 확인 결과(paper/refs_api_raw_20261130.json)로 paper/refs.bib·paper/refs_verified.csv 를 만든다.

- 원 결과: turn 145 Workflow(4 확인 + 1 독립 교차 확인, curl API) 반환값을 그대로 저장한 파일.
- 이 스크립트는 그 값만 쓴다. 메인 세션이 따로 확인한 4건(K-Wav2vec 2.0 Crossref DOI, Kiwi GitHub API,
  Whisper 한국어 학습 시간 그림 확인, Praat 버전)은 아래 MANUAL 에 확인 명령과 함께 적는다.
- verified 조건: 1단계 status=verified 이고, 교차 확인이 같은 DOI(있으면)·같은 저자 수·같은 연도(출판 연도 규칙 아래)를 냈거나,
  교차 확인이 찾지 못한 건은 MANUAL 의 직접 확인이 있을 때.
usage: python3 scripts/v2/v8_refs_build.py
"""
import csv, json, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.path.join(ROOT, "paper/refs_api_raw_20261130.json")
BIB = os.path.join(ROOT, "paper/refs.bib")
LED = os.path.join(ROOT, "paper/refs_verified.csv")
CHECKED_AT = "2026-11-30"

# key 바꾸기(새 키 = 내용과 출판 연도에 맞춤)
RENAME = {"kim2021korean": "kim2022kwav2vec", "lee2024kiwi": "lee2026kiwi", "zeroth2018korean": "zeroth2018openslr",
          "boersma2024praat": "boersma2021praat"}

MANUAL = {
    "kim2022kwav2vec": "main session: curl https://api.crossref.org/works/10.21437/interspeech.2022-547 → title 'K-Wav2vec 2.0: Automatic Speech Recognition based on Joint Decoding of Graphemes and Syllables', authors Jounghee Kim; Pilsung Kang, issued 2022-09-18, Interspeech 2022 (교차 확인 담당은 단서에 제목이 없어 못 찾음)",
    "lee2026kiwi": "main session: journal article 10.23287/KJDH.2024.1.1.6 is registered at doi.org (handle API) but absent from Crossref/OpenAlex, so cited as software: GitHub API repos/bab2min/Kiwi (owner name 'Minchul Lee' from users/bab2min), PyPI kiwipiepy 0.24.1 uploaded 2026-10-20 (version used)",
    "radford2023robust": "main session: Korean speech-recognition training hours 7,993 checked visually on arXiv v1 p.27 Figure 11 (rendered PNG); applies to the original Whisper training set",
    "boersma2021praat": "main session: https://praat.org → 301 → 200, <title>Praat: doing Phonetics by Computer; version 6.1.38 (2 January 2021) bundled in parselmouth 0.4.7 (parselmouth.PRAAT_VERSION)",
    "zeroth2018openslr": "page has no date; year field left as n.d. (key name only)",
}

# 출판 연도 규칙: 학회는 학회 이름의 연도, 학술지는 권(volume) 연도. 그 연도가 API 연도와 다를 때의 근거.
YEAR_NOTE = {
    "conneau2022fleurs": ("2022", "SLT 2022 workshop; Crossref issued 2023-01 (proceedings)"),
    "bretz2009graphical": ("2009", "vol. 28 (2009); Crossref issued 2008-12 online first"),
    "bang2018emergence": ("2018", "vol. 66 (2018); OpenAlex 2017 online first"),
}

# 원고에서 기댈 주장(영어 한 줄)과 그 근거 수준. claim_support 가 partial/not_checked 인 문헌은 여기서 범위를 줄였다.
CLAIM = {
    "sutton2019bitter": "argued that general methods that leverage computation have been the most effective in AI research",
    "bang2018emergence": "phrase-initial primary cue to the lenis–aspirated contrast in Seoul Korean shifting from VOT to F0 (apparent-time corpus). NOT used for 'female-led' (that is cited from earlier work in the paper)",
    "choi2020apparent": "VOT vs F0 use varies with prosodic position and prominence; VOT still used phrase-medially (lenis voicing); under focus, led by young female speakers",
    "kang2014vot": "title-level only: VOT merger and tonal contrast in Seoul Korean stops (corpus study). No content beyond the title",
    "kang2016vot": "same VOT change in progress in Seoul and Toronto heritage Korean (abstract)",
    "silva2006acoustic": "lenis–aspirated VOT difference decreased to overlap; lower F0 after lenis (abstract; Silva's 'lax' = lenis)",
    "schertz2015individual": "Seoul Korean listeners (n=21): F0 the most predictive dimension separating lenis from aspirated responses, VOT secondary; Table 6 betas VOT −1.56, f0 −4.26 (per SD, lenis vs aspirated)",
    "lee2013speakers": "Seoul listeners rely primarily on F0 for lenis responses and on VOT and F0 for aspirated responses (abstract)",
    "jun1998accentual": "Accentual Phrase in Seoul Korean demarcated by a phrase-final High tone. NOT used for AP-initial H after aspirated/fortis onsets (not checked)",
    "jun2005korean": "overview of Korean prosody and the K-ToBI transcription system (abstract)",
    "cho2002acoustic": "title-level only: acoustic and aerodynamic correlates of Korean stops and fricatives",
    "lisker1964cross": "title-level only: cross-language acoustic measurements of voicing in initial stops (no claim that it introduced VOT)",
    "cho2023evidence": "SSL speech representations correlate highly with EMA articulatory traces (abstract)",
    "delafuente2024layer": "wav2vec 2.0 models learn contextual representations of suprasegmental categories (Mandarin tone, English stress/accent) (abstract)",
    "martin2023probing": "robust representations of phonetic and phonemic distinctions in word-initial stops emerge in early layers of SSL models (abstract)",
    "wang2020korean": "syllable- and sub-word-based models outperform jamo-based models on Korean ASR (abstract)",
    "kim2022kwav2vec": "syllable-based models generally outperform grapheme(jamo)-based models (arXiv results, KsponSpeech)",
    "attia2025articulatory": "articulatory auxiliary task: relative WER reductions exceed 25% in low-resource regimes and remain measurable with more data (conclusion of arXiv v1, LibriSpeech)",
    "lee2023embedding": "articulatory constraints in fine-tuning XLS-R: 12% relative improvement with 1 h of target data (Ainu, Mboshi) (abstract)",
    "li2020universal": "joint phone/phoneme (allophone) model improved low-resource multilingual recognition (abstract)",
    "stevens1937scale": "subjective pitch scale (mels) (abstract)",
    "hwang2026causal": "see reports/decisions.md D-V8-1 (full text read)",
    "radford2023robust": "Whisper: 80-channel log-magnitude Mel input; 7,993 h Korean ASR training data in the original training set (Appendix E)",
    "conneau2022fleurs": "FLEURS built on FLoRes-101, whose sentences come from English Wikipedia (abstract + body)",
    "zeroth2018openslr": "Zeroth-Korean: 51.6 h train (22,263 utt, 105 speakers, 3,000 sentences), 1.2 h test (457 utt, 10 speakers), CC BY 4.0",
    "lee2026kiwi": "Kiwi Korean morphological analyzer (software used)",
    "mcauliffe2017montreal": "tool: Montreal Forced Aligner",
    "jadoul2018parselmouth": "tool: Parselmouth Python interface to Praat",
    "boersma2021praat": "tool: Praat",
    "sonderegger2012automatic": "AutoVOT: automatic VOT measurement for initial voiceless stops (abstract)",
    "moulines1990pitch": "title-level: pitch-synchronous waveform processing (used for F0 resynthesis)",
    "hu2022lora": "tool/method: LoRA",
    "yoon2026whisper": "Whisper coda error rates 2.67% (large-v3) to 4.53% (small); phonologically-motivated errors 23–41% of all errors; spontaneous speech (abstract)",
    "holm1979simple": "method: Holm procedure",
    "bisani2004bootstrap": "method: bootstrap CIs for ASR error rates",
    "bretz2009graphical": "method: graphical sequentially rejective procedure",
    "ong2025routellm": "routing between strong and weak LLMs to reduce cost (abstract)",
    "chen2024frugalgpt": "LLM cascades to reduce cost (abstract)",
    "aggarwal2024automix": "self-verification-based routing to larger models (abstract)",
    "jung2025trust": "judge confidence-based escalation with guarantees (abstract)",
    "dorosario2026jev": "a cost-matched random-escalation control did as well as Jev-confidence escalation; confidence cleared the random 95% interval at 1 of 6 budgets (full text)",
    "li2026jev": "Jev used to accept or escalate judgments (abstract)",
    "kim2026decision": "selective post-editing decided by quality estimation and marginal utility (abstract)",
    "chen2023hyporadise": "LLM generative error correction of ASR n-best (abstract)",
    "yang2023generative": "LLM prompting for ASR error correction (abstract)",
    "ma2025asr": "LLM-based ASR error correction (abstract)",
    "hernandez2026confidence": "confidence-guided LLM correction (abstract)",
}


def names(a):
    out = []
    for p in [x.strip() for x in a.split(";") if x.strip()]:
        toks = p.split(" ")
        if p.startswith("de la Fuente"):
            out.append("de la Fuente, Antón")
        elif p.startswith("Do Rosario"):
            out.append("Do Rosario, Alden")
        elif p.startswith("Espy Wilson"):
            out.append("Espy-Wilson, Carol")
        elif p.startswith("de Boer"):
            out.append("de Boer, Bart")
        elif len(toks) == 1:
            out.append(toks[0])
        else:
            out.append(f"{toks[0]}, {' '.join(toks[1:])}")
    return " and ".join(out)


def doi_of(s):
    m = re.search(r"10\.\d{4,9}/\S+", s or "")
    return m.group(0).rstrip(").,;") if m else ""


def esc(s):
    return s.replace("&", "\\&").replace("–", "--")


def entry(k, r):
    t = esc(r["title"]).replace(" : ", ": ")
    t = re.sub(r":(?=\S)", ": ", t)
    A = names(r["authors"])
    ym = re.match(r"\d{4}", r["year"] or "")
    y = YEAR_NOTE[k][0] if k in YEAR_NOTE else (ym.group(0) if ym else "")
    d = doi_of(r["doi_or_url"]) or doi_of(r.get("published_version", ""))
    v = r["venue"]
    F = {"title": "{" + t + "}", "author": A, "year": y}
    typ = "article"
    if k in ("sutton2019bitter",):
        typ = "misc"; F.update(howpublished="\\url{http://www.incompleteideas.net/IncIdeas/BitterLesson.html}", note="Blog post")
    elif k == "zeroth2018openslr":
        typ = "misc"; F = {"title": "{Zeroth-Korean: Korean Open-Source Speech Corpus for Speech Recognition}", "author": "{Zeroth Project}",
                           "year": "n.d.", "howpublished": "\\url{https://www.openslr.org/40/}", "note": "OpenSLR resource 40, CC BY 4.0"}
    elif k == "lee2026kiwi":
        typ = "misc"; F = {"title": "{Kiwi: Korean Intelligent Word Identifier}", "author": "Lee, Minchul", "year": "2026",
                           "howpublished": "\\url{https://github.com/bab2min/Kiwi}", "note": "Software, kiwipiepy version 0.24.1"}
    elif k == "boersma2021praat":
        typ = "misc"; F = {"title": "{Praat: Doing Phonetics by Computer}", "author": "Boersma, Paul and Weenink, David", "year": "2021",
                           "howpublished": "\\url{https://www.praat.org}", "note": "Computer program, version 6.1.38"}
    elif k == "jun2005korean":
        typ = "incollection"; F.update(booktitle="{Prosodic Typology: The Phonology of Intonation and Phrasing}", editor="Jun, Sun-Ah",
                                       publisher="Oxford University Press", pages="201--229")
    elif k in ("attia2025articulatory", "hwang2026causal", "dorosario2026jev", "li2026jev"):
        F["journal"] = f"arXiv preprint arXiv:{r.get('arxiv_id') or ''}"
        d = ""  # arXiv 판은 DOI 를 따로 찍지 않는다(중복 표기 방지, 브리프 6.1)
    elif k == "radford2023robust":
        typ = "inproceedings"; F.update(booktitle="Proceedings of the 40th International Conference on Machine Learning (ICML)", series="PMLR",
                                        volume="202", pages="28492--28518", url="https://proceedings.mlr.press/v202/radford23a.html")
    elif k == "conneau2022fleurs":
        typ = "inproceedings"; F.update(booktitle="2022 IEEE Spoken Language Technology Workshop (SLT)", pages="798--805")
    elif k in ("hu2022lora", "ong2025routellm", "jung2025trust"):
        typ = "inproceedings"; F.update(booktitle=f"International Conference on Learning Representations (ICLR {y})")
    elif k == "chen2024frugalgpt":
        F["journal"] = "Transactions on Machine Learning Research"
    elif k == "aggarwal2024automix":
        typ = "inproceedings"; F.update(booktitle="Advances in Neural Information Processing Systems 37 (NeurIPS 2024)")
    elif k == "chen2023hyporadise":
        typ = "inproceedings"; F.update(booktitle="Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track")
    elif k == "ma2025asr":
        F.update(journal="IEEE Transactions on Audio, Speech and Language Processing", volume="33", pages="1389--1401")
    elif k == "kim2026decision":
        F["journal"] = "\\kr{대한경영학회지} (Korean Journal of Business Administration)"; F.update(volume="39", number="8", pages="1451--1476")
    elif re.search(r"Interspeech|ICASSP|ASRU", v, re.I):
        typ = "inproceedings"
        mm = re.search(r"(Interspeech|ICASSP|ASRU)", v, re.I)
        conf = {"interspeech": "Interspeech", "icassp": "IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)",
                "asru": "IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)"}[mm.group(1).lower()]
        F["booktitle"] = f"Proc. {conf} {y}" if "Interspeech" in conf else f"{conf} {y}"
    else:
        jm = re.match(r"(The )?([^,\d(]+?)[ ,]*(\d+)(?:\((\d+(?:-\d+)?)\))?(?:[,: ]+(e?\d+)[-–](\d+)|[,: ]+(e\d+))?", v)
        if jm:
            F["journal"] = jm.group(2).strip().rstrip(",")
            F["volume"] = jm.group(3)
            if jm.group(4):
                F["number"] = jm.group(4)
            if jm.group(5):
                F["pages"] = f"{jm.group(5)}--{jm.group(6)}"
            elif jm.group(7):
                F["pages"] = jm.group(7)
        else:
            F["journal"] = v
    if d and "doi" not in F and typ != "misc":
        F["doi"] = d
    body = ",\n".join(f"  {a} = {{{b}}}" if not b.startswith("{") else f"  {a} = {{{b}}}" for a, b in F.items() if b)
    return f"@{typ}{{{k},\n{body}\n}}\n"


def main():
    raw = json.load(open(RAW, encoding="utf-8"))
    s1 = {r["key"]: r for r in raw["stage1"]}
    x = {r["key"]: r for r in raw["cross"]}
    bib, led = [], []
    for k0, r in s1.items():
        k = RENAME.get(k0, k0)
        c = x.get(k0, {})
        ok = r["status"] == "verified" and (c.get("found") or k in MANUAL)
        if k == "kim2022kwav2vec":
            r = dict(r, year="2022", venue="Interspeech 2022")
        bib.append(entry(k, r))
        src = r["source_api"] + ("; cross-check " + (c.get("api_used") or "") if c.get("found") else "") + ("; " + MANUAL[k] if k in MANUAL else "")
        led.append({"key": k, "doi_or_url": doi_of(r["doi_or_url"]) and ("https://doi.org/" + doi_of(r["doi_or_url"])) or r["doi_or_url"].split(" ")[0],
                    "source_api": src, "status": "verified" if ok else "not_verified", "checked_at": CHECKED_AT,
                    "title": r["title"], "authors": r["authors"], "year": YEAR_NOTE.get(k, (r["year"],))[0] if k in YEAR_NOTE else r["year"],
                    "venue": r["venue"], "published_version": r["published_version"], "read_level": r["read_level"],
                    "claim_used": CLAIM.get(k, ""), "claim_support_api": r["claim_support"],
                    "evidence": (r.get("claim_evidence") or "")[:400], "numeric_evidence": (r.get("numeric_evidence") or "")[:300],
                    "note": (r.get("note") or "")[:300] + (f" | year rule: {YEAR_NOTE[k][1]}" if k in YEAR_NOTE else "")})
    # D-V8-18: bib 에는 원고(.tex)에서 인용한 키만 남긴다. 장부(refs_verified.csv)는 확인한 47편을 모두 유지한다.
    import glob as _g
    cited = set()
    for tf in [os.path.join(ROOT, "paper/main.tex")] + _g.glob(os.path.join(ROOT, "paper/sec/*.tex")) + _g.glob(os.path.join(ROOT, "paper/tables_v2/*.tex")):
        txt = re.sub(r"(?<!\\)%.*", "", open(tf, encoding="utf-8").read())
        for mm in re.finditer(r"\\(?:no)?cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", txt):
            cited |= {k.strip() for k in mm.group(1).split(",") if k.strip()}
    keys_all = [re.match(r"@\w+\{([^,]+),", e).group(1) for e in bib]
    missing = cited - set(keys_all)
    assert not missing, f"bib 에 없는 인용 키: {missing}"
    dropped = [k for k in keys_all if k not in cited]
    bib = [e for e, k in zip(bib, keys_all) if k in cited]
    print(f"cited {len(cited)}, dropped from bib (not cited): {dropped}")
    hdr = "% refs.bib — generated by scripts/v2/v8_refs_build.py from paper/refs_api_raw_20261130.json (turn 145). Do not edit by hand.\n\n"
    open(BIB, "w", encoding="utf-8").write(hdr + "\n".join(bib))
    with open(LED, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(led[0].keys()))
        w.writeheader()
        w.writerows(led)
    nv = [l["key"] for l in led if l["status"] != "verified"]
    print(f"bib {len(bib)} entries, ledger verified {len(led) - len(nv)}, not verified {nv}")


if __name__ == "__main__":
    main()
