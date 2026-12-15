#!/usr/bin/env python3
"""V2 본 측정 (turn 106). 규칙 = reports/phase2_plan.md §10 (커밋 2388c8a 에 동결). 측정기 = phase2_lib.py (03a29df 동결).

단계
  --align   : Zeroth dev 200 + train 표본 962 를 MFA(korean_mfa)로 정렬. .lab = textnorm.normalize(정답). heavy 잠금 안에서.
  (기본)    : 토큰 추출 → 범주 대응 → A v2(+흔들기 4) → AutoVOT 15·5(+15 ms 흔들기 4) → F0(ac2, W1·W2·중간) → 폐쇄 구간 유성 비율
              → Whisper 정오(dev = v1 C0 wl3 clean, train = turn 106 전사) → 화자 z → 제외 사유 → results/v2/phase2/tokens.csv
전사·TextGrid·hyp 는 data/cache/ 아래에만. tokens.csv 에는 ID·음소 기호·색인·수치만.
  --test    : (turn 110, V3 사전등록 전 추가) Zeroth test 457발화를 같은 규칙으로 잰다. --ext 와 함께만.
              prereg/v2_phase2_test.md 가 git 에 커밋돼 있지 않으면 멈춘다. 캐시 data/cache/v2_phase2_test/,
              출력 results/v2/phase2/test/ (whisper_correct = wl3 clean, whisper_correct_wl3t = wl3t clean).
              dev+train 경로(기본·--ext)의 계산은 바꾸지 않았다(열 whisper_correct_wl3t·whisper_status_wl3t 만 추가, dev+train 에선 빈칸).
usage:
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_measure.py --align
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_measure.py [--workers 8]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_lib as L  # noqa: E402
import phase1_lib as P1  # noqa: E402

ROOT = L.ROOT
MFA_BIN = os.path.expanduser("~/miniconda3/envs/mfa312/bin")
CACHE = os.path.join(ROOT, "data", "cache", "v2_phase2")
TEST_MODE = os.environ.get("PHASE2_TEST") == "1"   # spawn 자식에도 전달
if TEST_MODE:
    CACHE = os.path.join(ROOT, "data", "cache", "v2_phase2_test")
OUT = os.path.join(ROOT, "results", "v2", "phase2")
SERIES_CLASSES = ("series_onset", "series_onset+coda")  # V1 phase1_run.py 와 같은 정의
STOP_CAT = {}
for base in ("p", "t", "k", "tɕ"):
    STOP_CAT[base] = "lenis"
    STOP_CAT[base + "ʰ"] = "aspirated"
    STOP_CAT[base + "͈"] = "fortis"
for v in ("b", "d", "ɡ", "g", "dʑ"):
    STOP_CAT[v] = "lenis"
VOICED = {"b", "d", "ɡ", "g", "dʑ"}
# turn 107 민감도판(--ext): korean_mfa 의 구개 파열(ㅣ 앞 ㄱ·ㅋ·ㄲ)과 유성·마찰 평음 이음. 규칙 §10.1(2388c8a)에는 없던 기호들
EXT_CAT = {"c": "lenis", "cʰ": "aspirated", "c͈": "fortis", "ɟ": "lenis", "β": "lenis", "ɣ": "lenis"}
EXT_VOICED = {"ɟ", "β", "ɣ"}
EXT_MODE = os.environ.get("PHASE2_EXT") == "1"
if EXT_MODE:   # spawn 자식 프로세스도 같은 음소표를 쓰게 환경 변수로 전달
    STOP_CAT.update(EXT_CAT)
    VOICED.update(EXT_VOICED)
VOC = set("aeiouɐɛɯʌøyɨɤæɔəw") | {"j", "ɰ"}
STOP_JAMO = set("ㄱㄲㅋㄷㄸㅌㅂㅃㅍㅈㅉㅊ")
JIT = [(-0.02, -0.02), (0.02, 0.02), (-0.02, 0.02), (0.02, -0.02)]
PAUSE_MIN = 0.050

# 속도: landmark_a 는 호출마다 발화 전체 Pitch(1 ms)를 다시 계산한다(v2 는 두 번). 같은 Sound·같은 floor/ceiling 이면 결과가 같으므로
# 이 스크립트 안에서만 결과를 캐시한다. phase2_lib.py 는 바꾸지 않는다(동결). 캐시 전후 값이 같은지는 turn 106 시험 실행에서 대조했다.
_VT = L.voicing_track
_VT_CACHE = {}


def _voicing_track_cached(snd, floor=75.0, ceiling=600.0, step=0.001):
    # turn 110 수정: 예전 키 id(snd) 는 Sound 가 해제된 뒤 같은 주소를 새 Sound 가 받으면(같은 화자 = 같은 floor·ceiling)
    # 앞 발화의 결과를 돌려줬다(dev 연기 시험에서 2발화 확인, reports/decisions.md D-V3-6 후보).
    # 이제 값에 Sound 객체를 함께 붙잡아 두어, 캐시에 있는 동안 그 주소가 재사용되지 않게 하고, 꺼낼 때 같은 객체인지도 확인한다.
    key = (id(snd), round(floor, 6), round(ceiling, 6), step)
    hit = _VT_CACHE.get(key)
    if hit is None or hit[0] is not snd:
        if len(_VT_CACHE) > 64:
            _VT_CACHE.clear()
        hit = (snd, _VT(snd, floor, ceiling, step))
        _VT_CACHE[key] = hit
    return hit[1]


L.voicing_track = _voicing_track_cached


def strip_mod(ph):
    return ph.replace("ʲ", "").replace("ʷ", "").replace("ː", "")


def is_voc(ph):
    return bool(ph) and strip_mod(ph)[:1] in VOC


def sex_map():
    m = {}
    for i, line in enumerate(open(os.path.join(ROOT, "data", "raw", "openslr_slr40", "AUDIO_INFO"), encoding="utf-8")):
        f = line.rstrip("\n").split("|")
        if i and len(f) >= 3:
            m[f[0]] = f[2]  # 0열 SPEAKERID, 2열 SEX 만
    return m


def load_test_items(split="test"):
    """Zeroth test 457발화. 정오는 v1 stt/wl3/clean·stt/wl3t/clean 의 hyp(V1 과 같은 C0 전사).
    split="dev" 는 --dry-dev 연기 시험용(같은 코드를 dev 200발화에 돌려 test 경로를 미리 검사)."""
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    items = [dict(id=d["id"], audio=d["audio"], ref=d["ref"], speaker=d["speaker"], split=split)
             for d in man if d["dataset"] == "zeroth" and d["split"] == split]
    for key, eng in (("hyp", "wl3"), ("hyp_wl3t", "wl3t")):
        hyp = {}
        for l in open(os.path.join(ROOT, "stt", eng, "clean", "hyp.jsonl"), encoding="utf-8"):
            d = json.loads(l)
            hyp[d["id"]] = d.get("hyp", "") if d.get("status", "ok") == "ok" else None
        for d in items:
            d[key] = hyp.get(d["id"])
    return sorted(items, key=lambda d: d["id"])


def prereg_committed():
    r = subprocess.run(["git", "-C", ROOT, "log", "--format=%H", "--", "prereg/v2_phase2_test.md"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def load_items():
    if TEST_MODE:
        return load_test_items()
    if os.environ.get("PHASE2_DRY_DEV") == "1":
        return load_test_items("dev")
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    dev = [dict(id=d["id"], audio=d["audio"], ref=d["ref"], speaker=d["speaker"], split="dev")
           for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"]
    tr = [dict(json.loads(l), split="train") for l in open(os.path.join(CACHE, "train_ref.jsonl"), encoding="utf-8")]
    hyp = {}
    for l in open(os.path.join(ROOT, "stt", "wl3", "clean", "hyp.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        hyp[d["id"]] = d.get("hyp", "") if d.get("status", "ok") == "ok" else None
    p = os.path.join(CACHE, "train_stt", "hyp.jsonl")
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            hyp[d["id"]] = d["hyp"] if d.get("status") == "ok" else None
    items = sorted(dev + tr, key=lambda d: d["id"])
    for d in items:
        d["hyp"] = hyp.get(d["id"])
    return items


def align(items):
    corpus = os.path.join(CACHE, "corpus")
    for d in items:
        spk = d["speaker"].split(":")[1]
        os.makedirs(os.path.join(corpus, spk), exist_ok=True)
        dst = os.path.join(corpus, spk, d["id"] + ".wav")
        if not os.path.exists(dst):
            os.symlink(os.path.join(ROOT, d["audio"]), dst)
        open(os.path.join(corpus, spk, d["id"] + ".lab"), "w", encoding="utf-8").write(P1.normalize(d["ref"]))
    env = dict(os.environ, PATH=MFA_BIN + ":/usr/bin:/bin:/usr/sbin:/sbin")
    cmd = [os.path.join(MFA_BIN, "mfa"), "align", corpus, "korean_mfa", "korean_mfa", os.path.join(CACHE, "aligned"),
           "--clean", "--num_jobs", "8", "--overwrite"]
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    with open(os.path.join(OUT, "mfa_align.log"), "w") as f:
        f.write("$ mfa align <cache>/corpus korean_mfa korean_mfa <cache>/aligned --clean --num_jobs 8 --overwrite\n")
        f.write("rc=%d elapsed=%.1fs n_utts=%d\n" % (r.returncode, time.time() - t0, len(items)))
        f.write(r.stderr[-6000:].replace(ROOT, "<ROOT>").replace(CACHE, "<cache>"))
    print("mfa rc", r.returncode, round(time.time() - t0, 1))


# ------------------------------------------------------------------ 발화 하나
def tg_path(d):
    return os.path.join(CACHE, "aligned", d["speaker"].split(":")[1], d["id"] + ".TextGrid")


def read_audio(d):
    import soundfile as sf
    x, sr = sf.read(os.path.join(ROOT, d["audio"]), dtype="float64")
    return (x if x.ndim == 1 else x.mean(axis=1)), sr


def spk_range(args):
    spk, ds = args
    import parselmouth
    snds = []
    for d in ds:
        x, sr = read_audio(d)
        snds.append(parselmouth.Sound(x, sampling_frequency=sr))
    fl, ce, nv = L.speaker_f0_range(snds)
    meds = []
    for s in snds:
        t, f = L.voicing_track(s, fl, ce, step=0.01)
        meds.extend(f[f > 0].tolist())
    return spk, dict(floor=fl, ceiling=ce, n_voiced_pass1=nv, median=float(np.median(meds)) if meds else None)


def whisper_states(rn, hn):
    """정규화 정답 rn 의 문자 색인 → (상태, v1 표면 라벨). eq / V1 error_class."""
    st = {}
    if hn is None:
        return st
    ops = P1.align_lex(rn, hn)
    sr = sh = None
    for op, i, j in ops:
        if op == "ins" or rn[i] == " ":
            continue
        if op == "eq":
            st[i] = ("eq", "")
            continue
        if op == "del":
            st[i] = ("deletion", "")
            continue
        c = P1.classify_op("sub", rn[i], hn[j])
        sc = ""
        if c["error_class"] in SERIES_CLASSES:
            if sr is None:
                sr, sh = P1.surface_map(rn), P1.surface_map(hn)
            a_, b_ = sr[i], sh[j]
            sc = "unknown" if (a_ is None or b_ is None) else (
                "orthographic" if P1.decompose(a_)[0] == P1.decompose(b_)[0] else "acoustic")
        st[i] = (c["error_class"], sc)
    return st


def measure_utt(args):
    d, rng = args
    import parselmouth
    out = dict(utt=d["id"], aligned=0, rows=[])
    tg = tg_path(d)
    if not os.path.exists(tg):
        return out
    out["aligned"] = 1
    t = L.read_tiers(tg)
    phones = t.get("phones", [])
    mwords = [w for w in t.get("words", []) if w[2]]
    rn = P1.normalize(d["ref"])
    rwords = rn.split(" ")
    # korean_mfa 는 어절을 형태소 단위 «단어»로 쪼갠다 → 글자 수로 다시 묶어 어절 구간을 만든다(이어 붙인 글자가 같아야 함)
    words, acc, k, a0, wmatch = [], "", 0, None, True
    for w in mwords:
        if k >= len(rwords):
            wmatch = False
            break
        if a0 is None:
            a0 = w[0]
        acc += w[2]
        if acc == rwords[k]:
            words.append((a0, w[1], rwords[k]))
            acc, a0, k = "", None, k + 1
        elif not rwords[k].startswith(acc):
            wmatch = False
            break
    wmatch = wmatch and k == len(rwords) and acc == ""
    if not wmatch:
        words = [(w[0], w[1], w[2]) for w in mwords]  # 대응 실패: 형태소 단어 그대로(범주는 map_fail)
    out["n_words_mfa"], out["n_words_ref"] = len(mwords), len(rwords)
    out["word_match"] = int(wmatch)
    # 정답 문자 색인: 어절 k 의 시작 색인
    starts, k0 = [], 0
    for w in rwords:
        starts.append(k0)
        k0 += len(w) + 1
    smap = P1.surface_map(rn)
    cpos = P1.char_positions(rn)
    wst = whisper_states(rn, P1.normalize(d["hyp"])) if d.get("hyp") is not None else None
    wst2 = whisper_states(rn, P1.normalize(d["hyp_wl3t"])) if d.get("hyp_wl3t") is not None else None
    x, sr = read_audio(d)
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    fl, ce, smed = rng["floor"], rng["ceiling"], rng["median"]
    pt, pf = L.voicing_track(snd, fl, ce, step=0.001)
    T = 1.0 / smed if smed else 0.008
    # 토큰
    toks = []
    for i, (a, b, ph) in enumerate(phones):
        if not ph:
            continue
        cat = STOP_CAT.get(strip_mod(ph))
        if not cat or i + 1 >= len(phones) or not is_voc(phones[i + 1][2]):
            continue
        wi = next((k for k, w in enumerate(words) if w[0] - 1e-6 <= a < w[1] - 1e-6), None)
        first = wi is not None and abs(words[wi][0] - a) < 1e-6
        prev = phones[i - 1] if i > 0 else None
        if first and (i == 0 or (prev[2] in ("", "sil", "sp", "spn") and (prev[1] - prev[0]) >= PAUSE_MIN)):
            pos = "initial_after_pause"
        elif first:
            pos = "initial_no_pause"
        else:
            pos = "medial"
        j = i + 1
        while j < len(phones) and strip_mod(phones[j][2]) in ("j", "w", "ɰ"):
            j += 1
        va, vb = (phones[j][0], phones[j][1]) if j < len(phones) and phones[j][2] else (phones[i + 1][0], phones[i + 1][1])
        spn = wi is not None and any(p[2] == "spn" and words[wi][0] - 1e-6 <= p[0] < words[wi][1] for p in phones)
        toks.append(dict(i=i, phone=ph, mfa_category=cat, voiced_allophone=int(strip_mod(ph) in VOICED), start=a, end=b,
                         vstart=phones[i + 1][0], va=va, vb=vb, wi=wi, position=pos, spn=spn))
    # 어절 안 대응
    byw = defaultdict(list)
    for tk in toks:
        byw[tk["wi"]].append(tk)
    for wi, tl in byw.items():
        ok = wmatch and wi is not None
        cand = []
        if ok:
            w = rwords[wi]
            for q in range(len(w)):
                ci = starts[wi] + q
                s = smap[ci]
                if s is not None and P1.decompose(s) and P1.decompose(s)[0] in STOP_JAMO:
                    cand.append(ci)
            ok = len(cand) == len(tl) and all(smap[starts[wi] + q] is not None for q in range(len(w)) if P1.is_hangul(w[q]))
        for n, tk in enumerate(tl):
            tk["ci"] = cand[n] if ok else None
    rows = []
    for k, tk in enumerate(toks):
        w0, w1 = tk["start"] - 0.02, tk["vstart"] + 0.03
        se = tk["vstart"] + 0.08
        A = L.landmark_a(x, sr, w0, w1, snd=snd, floor=fl, ceiling=ce, search_end=se)
        jit = [L.landmark_a(x, sr, w0 + p, w1 + q, snd=snd, floor=fl, ceiling=ce, search_end=se + q)["vot"] for p, q in JIT]
        on = A["onset"] if A.get("onset") else tk["vstart"]
        f_w1 = L.f0_at(pt, pf, on + 0.010, on + 0.030)
        f_w2 = L.f0_at(pt, pf, on, on + 3 * T)
        vm = (tk["va"] + tk["vb"]) / 2
        f_mid = L.f0_at(pt, pf, vm - 0.010, vm + 0.010)
        fx = [L.octave_fix(v, smed) for v in (f_w1, f_w2, f_mid)]
        # 폐쇄 구간 유성 비율 (A v2 와 같은 유성 판정: Pitch 유성 & 저역 에너지 ≥ 최대 −15 dB)
        c_end = A["burst"] if A.get("burst") else tk["end"] - 0.010
        clos = None
        if c_end - tk["start"] >= 0.020:
            lt, le = L.lf_energy_db(x, sr, tk["start"], tk["vb"])
            ref = le.max() if len(le) else None
            m = (pt >= tk["start"]) & (pt < c_end)
            if m.sum() >= 10 and ref is not None:
                lf_ok = np.interp(pt[m], lt, le) >= ref - 15.0
                clos = float(np.mean((pf[m] > 0) & lf_ok))
        ci = tk.get("ci")
        series = category = vctx = ""
        wc, wstat, v1s = "", "", ""
        wc2, wstat2 = "", ""
        if ci is not None:
            oc = P1.onset_cat(rn[ci])
            series = oc[1] if oc else "other"
            sc = P1.onset_cat(smap[ci])
            category = sc[1] if sc else "other"
            if not cpos[ci][1]:
                prev = smap[ci - 1] if ci > 0 else None
                vctx = "unknown" if prev is None else ("voiced" if P1.decompose(prev)[2] in P1.SONORANT_CODA else "voiceless")
            else:
                vctx = "boundary"
            if wst is not None:
                s_ = wst.get(ci)
                if s_ is not None:
                    wstat, v1s = s_
                    wc = 1 if wstat == "eq" else (0 if wstat in SERIES_CLASSES else "")
            if wst2 is not None:
                s2 = wst2.get(ci)
                if s2 is not None:
                    wstat2 = s2[0]
                    wc2 = 1 if wstat2 == "eq" else (0 if wstat2 in SERIES_CLASSES else "")
        rows.append(dict(
            token_id=f"{d['id']}#{k:03d}", split=d["split"], utt_id=d["id"], speaker=d["speaker"], phone=tk["phone"],
            mfa_category=tk["mfa_category"], series=series, category=category, position=tk["position"],
            voiced_allophone=tk["voiced_allophone"], voiced_context=vctx, word_idx=tk["wi"], char_idx=ci,
            mfa_start=round(tk["start"], 3), mfa_vowel_start=round(tk["vstart"], 3), mfa_stop_ms=round((tk["end"] - tk["start"]) * 1000, 1),
            win0=round(w0, 4), win1=round(w1, 4),
            burst_a=None if A.get("burst") is None else round(A["burst"], 4), onset_a=None if A.get("onset") is None else round(A["onset"], 4),
            vot_landmark_ms=None if A["vot"] is None else round(A["vot"], 1), landmark_fail=A.get("fail") or "",
            prevoiced=int(bool(A.get("prevoiced"))), jit_a=[None if v is None else round(v, 1) for v in jit],
            f0_onset_w1_hz=None if fx[0][0] is None else round(fx[0][0], 1), f0_onset_w2_hz=None if fx[1][0] is None else round(fx[1][0], 1),
            f0_mid_hz=None if fx[2][0] is None else round(fx[2][0], 1), octave_fixed=int(any(f for _, f in fx)),
            closure_voicing=None if clos is None else round(clos, 3),
            whisper_correct=wc, whisper_status=wstat, whisper_correct_wl3t=wc2, whisper_status_wl3t=wstat2, v1_surface_class=v1s, spn=int(tk["spn"]),
            dur=round(len(x) / sr, 4)))
    out["rows"] = rows
    out["n_tokens"] = len(rows)
    return out


def autovot_all(rows, key_windows, min_vot, tag, log):
    """key_windows: [(row_index, utt_id, (w0,w1))] → {row_index: vot}. 한 발화 안에서 겹치는 창은 다음 묶음으로."""
    res = {}
    pending = list(key_windows)
    rnd = 0
    while pending:
        byu, nxt = defaultdict(list), []
        for ri, u, (a, b) in pending:
            if all(b <= c or a >= e for (c, e), _ in byu[u]):
                byu[u].append(((a, b), ri))
            else:
                nxt.append((ri, u, (a, b)))
        batch, order = [], []
        for u, ws in byu.items():
            r0 = rows[ws[0][1]]
            batch.append((os.path.join(ROOT, r0["_audio"]), r0["dur"], [w for w, _ in ws]))
            order.append(ws)
        out, rc = L.autovot_batch(batch, os.path.join(CACHE, f"av_{tag}_{rnd}"), log, min_vot=min_vot)
        for (wav, _, _), ws in zip(batch, order):
            for (w, ri), r in zip(ws, out[wav]):
                res[ri] = r[2]
        pending, rnd = nxt, rnd + 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ext", action="store_true", help="민감도판: 구개 파열·유성 이음 기호를 토큰에 넣고 results/v2/phase2/ext_phoneset/ 에 쓴다")
    ap.add_argument("--test", action="store_true", help="Zeroth test (사전등록 커밋 뒤에만). --ext 와 함께")
    ap.add_argument("--dry-dev", action="store_true", help="test 경로 코드를 dev 200발화로 연기 시험(--out-dir 필수)")
    ap.add_argument("--out-dir", default=None, help="출력 폴더 덮어쓰기(재현 대조용). --test 와 함께 쓸 수 없다")
    a = ap.parse_args()
    global OUT, CACHE, TEST_MODE
    if a.test:
        if not a.ext:
            sys.exit("--test 는 --ext 와 함께만(D-V2-8: test 는 넓힌 음소판)")
        if a.out_dir:
            sys.exit("--test 는 출력 폴더를 바꿀 수 없다")
        if not prereg_committed():
            sys.exit("prereg/v2_phase2_test.md 가 git 에 커밋되지 않았다 — test 측정 금지(브리프 2장 4항)")
        os.environ["PHASE2_TEST"] = "1"
        TEST_MODE = True
        CACHE = os.path.join(ROOT, "data", "cache", "v2_phase2_test")
    if a.ext:
        os.environ["PHASE2_EXT"] = "1"
        global EXT_MODE
        EXT_MODE = True
        STOP_CAT.update(EXT_CAT)
        VOICED.update(EXT_VOICED)
        OUT = os.path.join(OUT, "test" if a.test else "ext_phoneset")
    if a.dry_dev:
        if not a.out_dir or a.test:
            sys.exit("--dry-dev 는 --out-dir 과 함께, --test 없이")
        os.environ["PHASE2_DRY_DEV"] = "1"
    if a.out_dir:
        OUT = os.path.abspath(a.out_dir)
    os.makedirs(OUT, exist_ok=True)
    items = load_items()
    if a.align:
        align(items)
        return
    t0 = time.time()
    byspk = defaultdict(list)
    for d in items:
        byspk[d["speaker"]].append(d)
    nw = min(a.workers, os.cpu_count() or 4)
    with Pool(nw) as pool:
        rng = dict(pool.map(spk_range, sorted(byspk.items())))
        res = pool.map(measure_utt, [(d, rng[d["speaker"]]) for d in items], chunksize=4)
    print("A·F0 done", round(time.time() - t0, 1), flush=True)
    rows = []
    aud = {d["id"]: d["audio"] for d in items}
    for r in res:
        for row in r["rows"]:
            row["_audio"] = aud[row["utt_id"]]
            rows.append(row)
    log = os.path.join(OUT, "autovot_main.log")
    open(log, "w").close()
    base = [(k, r["utt_id"], (r["win0"], r["win1"])) for k, r in enumerate(rows)]
    from concurrent.futures import ThreadPoolExecutor
    # §10.7: AutoVOT 는 같은 입력에서도 실행마다 일부 창의 값이 달라진다 → 15 ms 기본값은 3회 실행의 중앙값
    jobs = [(base, 15, "b15"), (base, 15, "b15r2"), (base, 15, "b15r3"), (base, 5, "b5")] + [
        ([(k, u, (round(w0 + p, 4), round(w1 + q, 4))) for k, u, (w0, w1) in base], 15, f"j{jn}") for jn, (p, q) in enumerate(JIT)]
    with ThreadPoolExecutor(len(jobs)) as ex:   # AutoVOT 호출은 각자 별도 프로세스(단일 스레드)
        outs = list(ex.map(lambda j: autovot_all(rows, j[0], j[1], j[2], log + "." + j[2]), jobs))
    runs15, v5, jit15 = outs[0:3], outs[3], outs[4:]
    v15 = {}
    for k in range(len(rows)):
        vals = [o.get(k) for o in runs15 if o.get(k) is not None]
        v15[k] = float(np.median(vals)) if vals else None
        rows[k]["autovot15_runs"] = [None if o.get(k) is None else round(o[k], 1) for o in runs15]
        rows[k]["autovot15_run_range"] = round(max(vals) - min(vals), 1) if len(vals) >= 2 else None
    print("AutoVOT done", round(time.time() - t0, 1), flush=True)
    sexes = sex_map()
    # 화자 z (모음 중간 F0 기준, 하한 30)
    st = lambda v: None if v is None else 12 * np.log2(v / 100.0)  # noqa: E731
    zref = {}
    for spk in byspk:
        v = [st(r["f0_mid_hz"]) for r in rows if r["speaker"] == spk and r["f0_mid_hz"] is not None]
        zref[spk] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v)) if len(v) >= 30 else (None, None, len(v))
    for k, r in enumerate(rows):
        r["vot_autovot_ms"] = None if v15.get(k) is None else round(v15[k], 1)
        r["vot_autovot5_ms"] = None if v5.get(k) is None else round(v5[k], 1)
        r["autovot_floor"] = int(r["vot_autovot_ms"] is not None and r["vot_autovot_ms"] <= 15.0)
        r["jit_av15"] = [None if j.get(k) is None else round(j[k], 1) for j in jit15]
        r["sex"] = sexes.get(r["speaker"].split(":")[1], "")
        mu, sd, n = zref[r["speaker"]]
        for src, dst in (("f0_onset_w1_hz", "f0_onset_st_z"), ("f0_onset_w2_hz", "f0_onset_w2_st_z"), ("f0_mid_hz", "f0_mid_st_z")):
            r[dst] = None if (mu is None or r[src] is None) else round((st(r[src]) - mu) / sd, 3)
        r["spk_n_f0mid"] = n
        # 제외 사유 (§10.4 순서)
        ja = r["jit_a"]
        if r["spn"]:
            ex = "spn"
        elif EXT_MODE and r["phone"].startswith("βʷ"):
            ex = "rounded_allophone"  # D-V2-8(turn 108): 원순 이음 βʷ 는 넣지 않고 제외 사유로 센다(토큰 수 대응을 위해 추출은 한다)
        elif r["char_idx"] is None:
            ex = "map_fail"
        elif r["landmark_fail"]:
            ex = r["landmark_fail"]
        elif any(v is None or abs(v - r["vot_landmark_ms"]) > 5 for v in ja):
            ex = "jitter_unstable"
        elif r["burst_a"] is not None and (r["burst_a"] - r["win0"] < 0.003 or r["win1"] - r["burst_a"] < 0.003):
            ex = "burst_at_edge"
        elif r["mfa_stop_ms"] < 20:
            ex = "short_stop"
        else:
            ex = ""
        r["exclude_reason"] = ex
    cols = ["token_id", "split", "utt_id", "speaker", "sex", "phone", "mfa_category", "series", "category", "position",
            "voiced_allophone", "voiced_context", "word_idx", "char_idx", "mfa_start", "mfa_vowel_start", "mfa_stop_ms",
            "win0", "win1", "burst_a", "onset_a", "vot_landmark_ms", "landmark_fail", "prevoiced", "vot_autovot_ms",
            "vot_autovot5_ms", "autovot_floor", "f0_onset_w1_hz", "f0_onset_w2_hz", "f0_mid_hz", "octave_fixed",
            "f0_onset_st_z", "f0_onset_w2_st_z", "f0_mid_st_z", "spk_n_f0mid", "closure_voicing", "whisper_correct",
            "whisper_status", "v1_surface_class", "exclude_reason", "whisper_correct_wl3t", "whisper_status_wl3t", "autovot15_run_range", "autovot15_runs", "jit_a", "jit_av15"]
    with open(os.path.join(OUT, "tokens.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["jit_a"], r["jit_av15"], r["autovot15_runs"] = json.dumps(r["jit_a"]), json.dumps(r["jit_av15"]), json.dumps(r["autovot15_runs"])
            w.writerow(r)
    utts = [dict(utt=r["utt"], split=next(d["split"] for d in items if d["id"] == r["utt"]), aligned=r["aligned"],
                 word_match=r.get("word_match"), n_tokens=r.get("n_tokens", 0)) for r in res]
    meta = dict(command=".venv/bin/python scripts/v2/phase2_measure.py --workers %d%s" % (nw, (" --ext" if a.ext else "") + (" --test" if a.test else "") + (" --dry-dev" if a.dry_dev else "")), phoneset_ext=bool(a.ext), git_commit=L.git_commit(),
                rules_commit="2388c8a", measurer_commit="03a29df", n_utts=len(items), n_tokens=len(rows),
                seconds=round(time.time() - t0, 1), speaker_ranges=rng,
                speaker_z_ref={k: dict(mean_st=v[0], sd_st=v[1], n=v[2]) for k, v in zref.items()}, utts=utts)
    json.dump(meta, open(os.path.join(OUT, "measure_meta.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: meta[k] for k in ("n_utts", "n_tokens", "seconds")}))


if __name__ == "__main__":
    main()
