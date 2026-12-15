#!/usr/bin/env python3
"""V4 ② (turn 114): RQ3 자극 후보 선택 — prereg/v2_phase3.md §2 토큰 조건 1~7 을 세 층에 적용한다.

입력(모두 V2·V4① 측정 산출물, Whisper 출력은 읽지 않는다)
  zeroth_dev·zeroth_train : results/v2/phase2/cachefix_ext/tokens.csv · measure_meta.json (캐시 수정 커밋 420d9f4 이후 재측정),
                            TextGrid data/cache/v2_phase2/aligned/
  fleurs_dev              : results/v2/phase3/fleurs_dev/tokens.csv · measure_meta.json, TextGrid data/cache/v2_phase3_fleurs_dev/aligned/
  분할                    : results/v2/rq3_split/speaker_split.json (sha256_of_strata 98bb69ab…) — 몰림 규칙 적용 전 split

조건 구현 (사전등록 문장 → 코드)
  1 position = initial_after_pause                → tokens.csv position 열
  2 category ∈ {lenis, aspirated}                 → tokens.csv category 열(정답 표면형 범주)
  3 exclude_reason 빈칸                           → tokens.csv exclude_reason 열
  4 발화 word_match = 1                           → measure_meta.json utts[].word_match
  5 뒤 모음 길이 ≥ 60 ms                          → «뒤 모음» = 파열음 바로 뒤 음소의 시작(MFA)부터 활음(j·w·ɰ)을 건너뛴
                                                    핵모음의 끝(MFA)까지 = phase2_measure.measure_utt 의 vstart→vb 구간.
                                                    한국어 중성(활음+모음)이 F0 조작 구간(§4 «모음 시작부터 모음 끝»)과 같다.
  6 목표 음절 앞뒤 50 ms 안 다른 파열 토큰 없음    → «목표 음절» = [파열음 MFA 시작, 핵모음 끝 vb]. «파열 토큰» = tokens.csv 의 토큰 정의
                                                    (STOP_CAT 넓힌판 기호 + 바로 뒤 모음, 범주·위치·제외 여부 무관). 다른 토큰의
                                                    파열음 MFA 구간 [시작, 끝] 이 [음절 시작 − 50 ms, 음절 끝 + 50 ms] 와 겹치면 탈락.
                                                    민감도 열 c6_broad: 받침 미파열음(k̚·t̚·p̚)과 모음 앞이 아닌 파열 기호까지 넣은 판(판정에 안 씀).
  7 원 토큰 VOT(A v2) ≥ 20 ms                     → tokens.csv vot_landmark_ms
품질 기준(§2) 중 SNR 은 원 음성만으로 계산되므로 열(snr_db·snr_pass)로 미리 낸다. 재합성 점검은 조작 코드(④)가 있어야 한다.
  → 둘 다 «항목 제외» 기준이고 몰림 규칙(③)의 입력이 아니다(reports/decisions.md D-V4-1). snr_pass 는 여기서 걸러 내지 않는다.
  SNR = 10·log10(목표 어절 구간 평균 에너지 / 발화 안 100 ms 창(10 ms 간격) 중 평균 에너지가 가장 낮은 창의 평균 에너지).
  «목표 어절» = phase2_measure 와 같은 규칙으로 형태소 단어를 정답 어절로 다시 묶은 구간(word_match=1 일 때만 정의).

출력: results/v2/phase3/candidates.csv (ID·범주·수치·조건 통과 열만. 전사 원문 없음), candidates_meta.json
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_candidates.py
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter

os.environ["PHASE2_EXT"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import phase2_lib as L  # noqa: E402
import phase1_lib as P1  # noqa: E402
import phase2_measure as M  # noqa: E402

ROOT = L.ROOT
OUT = os.path.join(ROOT, "results", "v2", "phase3")
SPLIT_SHA = "98bb69ab2a72059d9a5efa3646489cd031a34c1fb40e5f1f6714761b571f543b"
SRC = {
    "zeroth": dict(tokens="results/v2/phase2/cachefix_ext/tokens.csv", meta="results/v2/phase2/cachefix_ext/measure_meta.json",
                   aligned="data/cache/v2_phase2/aligned"),
    "fleurs": dict(tokens="results/v2/phase3/fleurs_dev/tokens.csv", meta="results/v2/phase3/fleurs_dev/measure_meta.json",
                   aligned="data/cache/v2_phase3_fleurs_dev/aligned"),
}
GLIDES = ("j", "w", "ɰ")
UNRELEASED = {"k̚", "t̚", "p̚"}
VOWEL_MIN, NEIGH, VOT_MIN, SNR_MIN = 0.060, 0.050, 20.0, 15.0


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def stop_base(ph):
    return M.STOP_CAT.get(M.strip_mod(ph)) is not None


def utt_tokens(phones):
    """phase2_measure.measure_utt 와 같은 순서로 토큰(파열 기호 + 바로 뒤 모음)을 다시 센다 → [(phone 색인, vstart, va, vb)]."""
    toks = []
    for i, (a, b, ph) in enumerate(phones):
        if not ph or not stop_base(ph) or i + 1 >= len(phones) or not M.is_voc(phones[i + 1][2]):
            continue
        j = i + 1
        while j < len(phones) and M.strip_mod(phones[j][2]) in GLIDES:
            j += 1
        va, vb = (phones[j][0], phones[j][1]) if j < len(phones) and phones[j][2] else (phones[i + 1][0], phones[i + 1][1])
        toks.append((i, phones[i + 1][0], va, vb))
    return toks


def word_spans(tiers, ref):
    """phase2_measure.measure_utt 의 어절 다시 묶기와 같은 규칙. word_match 실패면 None."""
    mwords = [w for w in tiers.get("words", []) if w[2]]
    rwords = P1.normalize(ref).split(" ")
    words, acc, k, a0 = [], "", 0, None
    for w in mwords:
        if k >= len(rwords):
            return None
        if a0 is None:
            a0 = w[0]
        acc += w[2]
        if acc == rwords[k]:
            words.append((a0, w[1]))
            acc, a0, k = "", None, k + 1
        elif not rwords[k].startswith(acc):
            return None
    return words if (k == len(rwords) and acc == "") else None


def snr_db(x, sr, a, b):
    e = x ** 2
    seg = e[int(a * sr):int(b * sr)]
    w, h = int(0.100 * sr), int(0.010 * sr)
    if len(seg) == 0 or len(e) < w:
        return None
    c = np.concatenate([[0.0], np.cumsum(e)])
    starts = np.arange(0, len(e) - w + 1, h)
    win = (c[starts + w] - c[starts]) / w
    floor = float(win.min())
    return float(10 * np.log10(np.mean(seg) / max(floor, 1e-20)))


def main():
    sp = json.load(open(os.path.join(ROOT, "results", "v2", "rq3_split", "speaker_split.json"), encoding="utf-8"))
    assert sp["sha256_of_strata"] == SPLIT_SHA, "분할 파일 sha 불일치"
    strata = sp["strata"]
    unit_split = {}
    for st in ("zeroth_dev", "zeroth_train", "fleurs_dev"):
        for u in strata[st]["develop"]:
            unit_split[(st, u)] = "develop"
        for u in strata[st]["confirm"]:
            unit_split[(st, u)] = "confirm"
    man = {}
    for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        man[d["id"]] = d
    # Zeroth 학습 표본 962발화는 manifest 에 없다 → V2 측정 입력 목록(phase2_measure.load_items 와 같은 파일)
    for l in open(os.path.join(ROOT, "data", "cache", "v2_phase2", "train_ref.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        assert d["id"] not in man
        man[d["id"]] = dict(d, dataset="zeroth", split="train")
    rows_out, checks = [], Counter()
    inputs = {}
    for src, cfg in SRC.items():
        tp, mp = os.path.join(ROOT, cfg["tokens"]), os.path.join(ROOT, cfg["meta"])
        inputs[cfg["tokens"]] = sha(tp)
        meta = json.load(open(mp, encoding="utf-8"))
        wm = {u["utt"]: u.get("word_match") for u in meta["utts"]}
        toks = list(csv.DictReader(open(tp, encoding="utf-8")))
        byutt = {}
        for r in toks:
            byutt.setdefault(r["utt_id"], []).append(r)
        for utt, rs in sorted(byutt.items()):
            d = man[utt]
            if src == "fleurs":
                assert d["dataset"] == "fleurs" and d["split"] == "dev"
                stratum, unit = "fleurs_dev", d["sent_group"]
            else:
                assert d["dataset"] == "zeroth" and d["split"] in ("dev", "train")
                stratum = "zeroth_dev" if d["split"] == "dev" else "zeroth_train"
                unit = d["speaker"].split(":")[1]
            split0 = unit_split[(stratum, unit)]
            spk_dir = rs[0]["speaker"].split(":")[1]
            tiers = L.read_tiers(os.path.join(ROOT, cfg["aligned"], spk_dir, utt + ".TextGrid"))
            phones = tiers.get("phones", [])
            tk = utt_tokens(phones)
            assert len(tk) == len(rs), f"{utt}: 토큰 수 {len(tk)} ≠ tokens.csv {len(rs)}"
            stop_iv = [(i, phones[i][0], phones[i][1]) for i, (_, _, ph) in enumerate(phones) if ph and stop_base(ph)]
            broad_iv = stop_iv + [(i, phones[i][0], phones[i][1]) for i, (_, _, ph) in enumerate(phones) if ph in UNRELEASED]
            tok_iv = [(t[0], phones[t[0]][0], phones[t[0]][1]) for t in tk]
            words = None
            x = sr = None
            for r in rs:
                k = int(r["token_id"].split("#")[1])
                i, vstart, va, vb = tk[k]
                assert phones[i][2] == r["phone"] and abs(round(phones[i][0], 3) - float(r["mfa_start"])) < 1e-6, f"{r['token_id']} 대응 실패"
                s0 = phones[i][0]
                lo, hi = s0 - NEIGH, vb + NEIGH
                near = [(b0, b1) for j, b0, b1 in tok_iv if j != i and b1 > lo and b0 < hi]
                near_b = [(b0, b1) for j, b0, b1 in broad_iv if j != i and b1 > lo and b0 < hi]
                vot = float(r["vot_landmark_ms"]) if r["vot_landmark_ms"] not in ("", None) else None
                c = dict(
                    c1_position=int(r["position"] == "initial_after_pause"),
                    c2_category=int(r["category"] in ("lenis", "aspirated")),
                    c3_no_exclude=int(r["exclude_reason"] == ""),
                    c4_word_match=int(wm.get(utt) == 1),
                    c5_vowel60=int(vb - vstart >= VOWEL_MIN - 1e-9),
                    c6_no_stop50=int(not near),
                    c7_vot20=int(vot is not None and vot >= VOT_MIN),
                )
                snr = None
                if c["c4_word_match"] and r["word_idx"] not in ("", None):
                    if words is None:
                        words = word_spans(tiers, d["ref"]) or []
                    wi = int(r["word_idx"])
                    if wi < len(words):
                        if x is None:
                            x, sr = sf.read(os.path.join(ROOT, d["audio"]), dtype="float64")
                            x = x if x.ndim == 1 else x.mean(axis=1)
                        snr = snr_db(x, sr, *words[wi])
                p12347 = all(c[k_] for k_ in ("c1_position", "c2_category", "c3_no_exclude", "c4_word_match", "c7_vot20"))
                rows_out.append(dict(
                    token_id=r["token_id"], stratum=stratum, unit=unit, split_initial=split0, utt_id=utt, phone=r["phone"],
                    category=r["category"], position=r["position"], exclude_reason=r["exclude_reason"],
                    vot_a_ms=vot, vowel_ms=round((vb - vstart) * 1000, 1), vowel_nucleus_ms=round((vb - va) * 1000, 1),
                    syll_start=round(s0, 4), syll_end=round(vb, 4), n_stop_tokens_within50=len(near), **c,
                    c6_broad=int(not near_b), pass_c12347=int(p12347), candidate=int(p12347 and c["c5_vowel60"] and c["c6_no_stop50"]),
                    snr_db=None if snr is None else round(snr, 2), snr_pass="" if snr is None else int(snr >= SNR_MIN)))
                checks[src] += 1
    cols = list(rows_out[0].keys())
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    # 요약
    def cnt(pred):
        c = Counter()
        for r in rows_out:
            if pred(r):
                c[(r["stratum"], r["split_initial"], r["category"])] += 1
        return {f"{a}|{b}|{cc}": v for (a, b, cc), v in sorted(c.items())}
    zeroth = lambda r: r["stratum"].startswith("zeroth")  # noqa: E731
    rep = dict(pass_c12347_zeroth=sum(r["pass_c12347"] for r in rows_out if zeroth(r)),
               pass_c12347_zeroth_develop=sum(r["pass_c12347"] for r in rows_out if zeroth(r) and r["split_initial"] == "develop"),
               pass_c12347_zeroth_confirm=sum(r["pass_c12347"] for r in rows_out if zeroth(r) and r["split_initial"] == "confirm"))
    rep["matches_prereg_833_160_673"] = (rep["pass_c12347_zeroth"], rep["pass_c12347_zeroth_develop"], rep["pass_c12347_zeroth_confirm"]) == (833, 160, 673)
    meta = dict(
        command=".venv/bin/python scripts/v2/phase3_candidates.py", git_commit=git_head(), inputs_sha256=inputs,
        speaker_split_sha256_of_strata=SPLIT_SHA, n_tokens_read=dict(checks),
        rules=dict(c5="vowel_ms = 핵모음 끝(MFA) − 파열음 뒤 첫 음소 시작(MFA) ≥ 60 ms (활음 포함 중성)",
                   c6="다른 토큰(파열 기호+뒤 모음)의 파열음 MFA 구간이 [파열 시작−50 ms, 핵모음 끝+50 ms] 와 겹치지 않음",
                   c6_broad="민감도: 받침 미파열음·모음 앞 아닌 파열 기호 포함(판정에 안 씀)",
                   snr="§2 품질 기준 SNR(≥15 dB) — 열만 계산, 항목 제외는 ④에서 재합성 점검과 함께(D-V4-1)"),
        reproduce_prereg=rep,
        counts=dict(pass_c12347=cnt(lambda r: r["pass_c12347"]), candidate_c1to7=cnt(lambda r: r["candidate"]),
                    candidate_and_snr=cnt(lambda r: r["candidate"] and r["snr_pass"] == 1),
                    candidate_c6broad=cnt(lambda r: r["pass_c12347"] and r["c5_vowel60"] and r["c6_broad"])))
    json.dump(meta, open(os.path.join(OUT, "candidates_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False))
    print(json.dumps(meta["counts"]["candidate_c1to7"], ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
