#!/usr/bin/env python3
"""V2 dev 연기 시험 (turn 105 지시 5).

Zeroth dev clean 20발화(화자 20명 × 1발화, 화자별 id 정렬 첫 발화)를 MFA 로 정렬하고,
모음 앞 파열음·파찰음 토큰을 뽑아 세 측정기(AutoVOT·랜드마크 A·B)와 F0 두 창을 돌린다.
본 계산이 아니라 «파이프라인이 끝까지 도는가»와 정렬 성공률·토큰 수·범주별 수·휴지 뒤 어두 비율을 본다.
덧붙여 (i) 정렬 경계 ±20 ms 흔들기에 대한 측정값 변화, (ii) F0 시작부 두 창의 평·격 차를 기술 통계로만 낸다.

입력 .lab(정답 전사)·TextGrid 는 data/cache/v2_phase2_smoke/ 에만 둔다(git 제외). 결과에는 token_id·음소 기호·시간만.
usage:
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- \
    <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_smoke.py            # 정렬 + 측정
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_smoke.py --no-align   # 정렬 재사용
"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import parselmouth
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_lib as L  # noqa: E402

ROOT = L.ROOT
MFA_BIN = os.path.expanduser("~/miniconda3/envs/mfa312/bin")
WORK = os.path.join(ROOT, "data", "cache", "v2_phase2_smoke")
OUT = os.path.join(ROOT, "results", "v2", "phase2", "smoke")
STOP_CAT = {}
for base in ("p", "t", "k", "tɕ"):
    STOP_CAT[base] = "lenis"
    STOP_CAT[base + "ʰ"] = "aspirated"
    STOP_CAT[base + "͈"] = "fortis"
for v in ("b", "d", "ɡ", "g", "dʑ"):
    STOP_CAT[v] = "lenis"  # 유성 이음(voiced_allophone=1)
VOICED = {"b", "d", "ɡ", "g", "dʑ"}
VOC = set("aeiouɐɛɯʌøyɨɤæɔəw") | {"j", "ɰ"}
JIT = [(-0.02, -0.02), (0.02, 0.02), (-0.02, 0.02), (0.02, -0.02)]  # (시작 이동, 끝 이동)


def strip_mod(ph):
    return ph.replace("ʲ", "").replace("ʷ", "").replace("ː", "")


def is_voc(ph):
    return bool(ph) and strip_mod(ph)[:1] in VOC


def sex_map():
    m = {}
    for i, line in enumerate(open(os.path.join(ROOT, "data", "raw", "openslr_slr40", "AUDIO_INFO"), encoding="utf-8")):
        f = line.rstrip("\n").split("|")
        if i == 0 or len(f) < 3:
            continue
        m[f[0]] = f[2]  # 0=SPEAKERID, 2=SEX (1열 이름은 읽지 않음)
    return m


def align(items):
    corpus = os.path.join(WORK, "corpus")
    for d in items:
        spk = d["speaker"].split(":")[1]
        os.makedirs(os.path.join(corpus, spk), exist_ok=True)
        dst = os.path.join(corpus, spk, d["id"] + ".wav")
        if not os.path.exists(dst):
            os.symlink(os.path.join(ROOT, d["audio"]), dst)
        open(os.path.join(corpus, spk, d["id"] + ".lab"), "w", encoding="utf-8").write(d["ref"])
    env = dict(os.environ, PATH=MFA_BIN + ":/usr/bin:/bin:/usr/sbin:/sbin")
    cmd = [os.path.join(MFA_BIN, "mfa"), "align", corpus, "korean_mfa", "korean_mfa", os.path.join(WORK, "aligned"),
           "--clean", "--num_jobs", "4", "--overwrite"]
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    with open(os.path.join(OUT, "mfa_align.log"), "w") as f:
        f.write("$ mfa align <cache>/corpus korean_mfa korean_mfa <cache>/aligned --clean --num_jobs 4 --overwrite\n")
        f.write("rc=%d elapsed=%.1fs\n" % (r.returncode, time.time() - t0))
        f.write(r.stderr[-6000:].replace(ROOT, "<ROOT>"))
    return r.returncode, time.time() - t0


def tokens_of(tg_path):
    t = L.read_tiers(tg_path)
    phones = t.get("phones", [])
    words = [w for w in t.get("words", []) if w[2]]
    wstarts = {round(w[0], 3) for w in words}
    toks = []
    for i, (a, b, ph) in enumerate(phones):
        if not ph:
            continue
        cat = STOP_CAT.get(strip_mod(ph))
        if not cat or i + 1 >= len(phones) or not is_voc(phones[i + 1][2]):
            continue
        prev = phones[i - 1][2] if i > 0 else ""
        after_pause = (i == 0) or prev in ("", "sil", "sp", "spn")
        wi = round(a, 3) in wstarts
        # 모음 구간: 다음 음소(활음이면 그다음까지)
        j = i + 1
        while j < len(phones) and strip_mod(phones[j][2]) in ("j", "w", "ɰ"):
            j += 1
        va, vb = (phones[j][0], phones[j][1]) if j < len(phones) and phones[j][2] else (phones[i + 1][0], phones[i + 1][1])
        toks.append(dict(phone=ph, category=cat, voiced_allophone=int(strip_mod(ph) in VOICED), start=a, end=b,
                         vowel_start=phones[i + 1][0], v_a=va, v_b=vb,
                         position="initial" if wi else "medial", after_pause=int(bool(wi and after_pause))))
    return toks, len(words), sum(1 for w in words if w[2] in ("<unk>", "spn"))


def summarize(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return dict(n=0)
    return dict(n=len(v), median=round(float(np.median(v)), 1), q25=round(float(np.percentile(v, 25)), 1),
                q75=round(float(np.percentile(v, 75)), 1), mean=round(float(np.mean(v)), 1))


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    man = [__import__("json").loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    dev = sorted([d for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"], key=lambda d: d["id"])
    first = {}
    for d in dev:
        first.setdefault(d["speaker"], d)
    items = [first[k] for k in sorted(first)]
    rc, el = (0, 0.0)
    if "--no-align" not in sys.argv:
        rc, el = align(items)
    sexes = sex_map()
    rows, per_utt = [], []
    av_items = {k: [] for k in ["base", "b15"] + ["j%d" % i for i in range(len(JIT))]}
    cache = {}
    for d in items:
        spk = d["speaker"].split(":")[1]
        tg = os.path.join(WORK, "aligned", spk, d["id"] + ".TextGrid")
        if not os.path.exists(tg):
            per_utt.append(dict(utt=d["id"], aligned=0))
            continue
        toks, nw, noov = tokens_of(tg)
        per_utt.append(dict(utt=d["id"], aligned=1, n_words=nw, n_oov=noov, n_tokens=len(toks)))
        x, sr = sf.read(os.path.join(ROOT, d["audio"]), dtype="float64")
        if x.ndim > 1:
            x = x.mean(axis=1)
        snd = parselmouth.Sound(x, sampling_frequency=sr)
        fl, ce, nv = L.speaker_f0_range([snd])
        pt, pf = L.voicing_track(snd, fl, ce, step=0.001)
        spk_med = float(np.median(pf[pf > 0])) if (pf > 0).sum() > 20 else None
        cache[d["id"]] = (x, sr, snd)
        dur = len(x) / sr
        for k, tk in enumerate(toks):
            tid = f"{d['id']}#{k:03d}"
            w0, w1 = tk["start"] - 0.02, tk["vowel_start"] + 0.03
            se = tk["vowel_start"] + 0.08
            A = L.landmark_a(x, sr, w0, w1, snd=snd, floor=fl, ceiling=ce, search_end=se)
            B = L.landmark_b(x, sr, w0, w1, search_end=se)
            jit = []
            for ds, de in JIT:
                Aj = L.landmark_a(x, sr, w0 + ds, w1 + de, snd=snd, floor=fl, ceiling=ce, search_end=se + de)
                jit.append(Aj["vot"])
            on = A["onset"] if A.get("onset") else tk["vowel_start"]
            T = 1.0 / spk_med if spk_med else 0.008
            f_w1 = L.f0_at(pt, pf, on + 0.010, on + 0.030)
            f_w2 = L.f0_at(pt, pf, on, on + 3 * T)
            vm = (tk["v_a"] + tk["v_b"]) / 2
            f_mid = L.f0_at(pt, pf, vm - 0.010, vm + 0.010)
            fix = []
            for v in (f_w1, f_w2, f_mid):
                vv, fx = L.octave_fix(v, spk_med)
                fix.append((vv, fx))
            rows.append(dict(token_id=tid, speaker=d["speaker"], sex=sexes.get(spk, ""), phone=tk["phone"],
                             category=tk["category"], voiced_allophone=tk["voiced_allophone"], position=tk["position"],
                             after_pause=tk["after_pause"], mfa_stop_ms=round((tk["end"] - tk["start"]) * 1000, 1),
                             mfa_start=round(tk["start"], 3), mfa_vowel_start=round(tk["vowel_start"], 3),
                             burst_a=None if A.get("burst") is None else round(A["burst"], 4),
                             onset_a=None if A.get("onset") is None else round(A["onset"], 4),
                             vot_landmark_ms=None if A["vot"] is None else round(A["vot"], 1),
                             landmark_fail=A.get("fail") or "", prevoiced=int(bool(A.get("prevoiced"))),
                             vot_landmark_b_ms=None if B["vot"] is None else round(B["vot"], 1),
                             vot_landmark_jit=[None if v is None else round(v, 1) for v in jit],
                             f0_onset_w1_hz=None if fix[0][0] is None else round(fix[0][0], 1),
                             f0_onset_w2_hz=None if fix[1][0] is None else round(fix[1][0], 1),
                             f0_mid_hz=None if fix[2][0] is None else round(fix[2][0], 1),
                             octave_fixed=int(any(f for _, f in fix)), spk_f0_floor=round(fl, 1), spk_f0_ceiling=round(ce, 1),
                             spk_f0_median=None if spk_med is None else round(spk_med, 1)))
            av_items["base"].append((d["id"], dur, (round(w0, 4), round(w1, 4)), len(rows) - 1))
            av_items["b15"].append((d["id"], dur, (round(w0, 4), round(w1, 4)), len(rows) - 1))
            for i, (ds, de) in enumerate(JIT):
                av_items["j%d" % i].append((d["id"], dur, (round(w0 + ds, 4), round(w1 + de, 4)), len(rows) - 1))
    # AutoVOT: 발화별로 겹치지 않는 창만 한 TextGrid 에 — 겹치면 다음 묶음으로
    log = os.path.join(OUT, "autovot.log")
    open(log, "w").close()
    wavdir = os.path.join(WORK, "wav16")
    os.makedirs(wavdir, exist_ok=True)
    for key, lst in av_items.items():
        res = {}
        pending = list(lst)
        rnd = 0
        while pending:
            byutt, nxt = {}, []
            for it in pending:
                u, dur, (a, b), ri = it
                ws = byutt.setdefault(u, [])
                if all(b <= c or a >= dd for (c, dd), _ in ws):
                    ws.append(((a, b), ri))
                else:
                    nxt.append(it)
            batch = []
            for u, ws in byutt.items():
                wav = os.path.join(wavdir, f"{u}__{key}_{rnd}.wav")
                x, sr, _ = cache[u]
                sf.write(wav, x, sr, subtype="PCM_16")
                batch.append((wav, len(x) / sr, [w for w, _ in ws]))
            out, rc_av = L.autovot_batch(batch, os.path.join(WORK, f"av_{key}_{rnd}"), log, min_vot=15 if key == "b15" else 5)
            for (wav, dur, wins), u in zip(batch, byutt):
                for (w, ri), r in zip(byutt[u], out[wav]):
                    res[ri] = r[2]
                    if key == "base":
                        rows[ri]["burst_autovot"] = None if r[3] is None else round(r[3], 4)
            pending, rnd = nxt, rnd + 1
        for ri, v in res.items():
            if key == "base":
                rows[ri]["vot_autovot_ms"] = None if v is None else round(v, 1)
            elif key == "b15":
                rows[ri]["vot_autovot15_ms"] = None if v is None else round(v, 1)
            else:
                rows[ri].setdefault("vot_autovot_jit", [None] * len(JIT))
                rows[ri]["vot_autovot_jit"][int(key[1:])] = None if v is None else round(v, 1)
    # ---- 요약
    n_al = sum(u["aligned"] for u in per_utt)
    cats = {}
    for c in ("lenis", "aspirated", "fortis"):
        rr = [r for r in rows if r["category"] == c]
        ap = [r for r in rr if r["after_pause"]]
        cats[c] = dict(n=len(rr), n_initial=sum(r["position"] == "initial" for r in rr), n_after_pause=len(ap),
                       n_voiced_allophone=sum(r["voiced_allophone"] for r in rr),
                       vot_autovot=summarize([r.get("vot_autovot_ms") for r in rr]),
                       vot_autovot15=summarize([r.get("vot_autovot15_ms") for r in rr]),
                       vot_landmark_a=summarize([r["vot_landmark_ms"] for r in rr]),
                       vot_landmark_b=summarize([r["vot_landmark_b_ms"] for r in rr]),
                       vot_autovot_after_pause=summarize([r.get("vot_autovot_ms") for r in ap]),
                       vot_landmark_a_after_pause=summarize([r["vot_landmark_ms"] for r in ap]))
    both = [r for r in rows if r.get("vot_autovot_ms") is not None and r["vot_landmark_ms"] is not None]
    agree = {}
    for c in ("all", "lenis", "aspirated", "fortis"):
        rr = [r for r in both if c == "all" or r["category"] == c]
        if len(rr) >= 3:
            a = np.array([r["vot_autovot_ms"] for r in rr])
            b = np.array([r["vot_landmark_ms"] for r in rr])
            agree[c] = dict(n=len(rr), mae_ms=round(float(np.mean(np.abs(a - b))), 1),
                            mean_av_minus_a_ms=round(float(np.mean(a - b)), 1),
                            pearson_r=round(float(np.corrcoef(a, b)[0, 1]), 3) if len(rr) > 2 else None)
    jit = {}
    for name, base, jk in (("landmark_a", "vot_landmark_ms", "vot_landmark_jit"), ("autovot", "vot_autovot_ms", "vot_autovot_jit")):
        per = []
        for i in range(len(JIT)):
            d = [r[jk][i] - r[base] for r in rows if r.get(base) is not None and r.get(jk) and r[jk][i] is not None]
            lost = sum(1 for r in rows if r.get(base) is not None and r.get(jk) and r[jk][i] is None)
            per.append(dict(shift_start_ms=int(JIT[i][0] * 1000), shift_end_ms=int(JIT[i][1] * 1000), n=len(d),
                            median_abs_change_ms=round(float(np.median(np.abs(d))), 1) if d else None,
                            share_change_gt5ms=round(float(np.mean(np.abs(np.array(d)) > 5)), 3) if d else None,
                            n_lost=lost))
        jit[name] = per
    # F0 두 창: 평 vs 격 (어두 휴지 뒤 / 전체 어두), 화자 내 반음 차
    def st(v, r):
        return None if v is None or r is None else 12 * np.log2(v / r)
    f0cmp = {}
    for wname in ("f0_onset_w1_hz", "f0_onset_w2_hz", "f0_mid_hz"):
        for sel_name, sel in (("initial", lambda r: r["position"] == "initial"), ("after_pause", lambda r: r["after_pause"] == 1)):
            vals = {c: [st(r[wname], r["spk_f0_median"]) for r in rows if r["category"] == c and sel(r)] for c in ("lenis", "aspirated", "fortis")}
            vals = {c: [x for x in v if x is not None] for c, v in vals.items()}
            f0cmp[f"{wname}|{sel_name}"] = {c: dict(n=len(v), median_st_re_spk=round(float(np.median(v)), 2) if v else None) for c, v in vals.items()}
            if vals["lenis"] and vals["aspirated"]:
                f0cmp[f"{wname}|{sel_name}"]["asp_minus_len_st"] = round(float(np.median(vals["aspirated"]) - np.median(vals["lenis"])), 2)
    nmiss = {k: sum(1 for r in rows if r[k] is None) for k in ("f0_onset_w1_hz", "f0_onset_w2_hz", "f0_mid_hz")}
    summ = dict(command="/usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/phase2_smoke.py",
                git_commit=L.git_commit(), mfa_rc=rc, mfa_elapsed_sec=round(el, 1), n_utts=len(items),
                n_speakers=len({d["speaker"] for d in items}), n_aligned=n_al, align_success_rate=round(n_al / len(items), 3),
                n_oov_words=sum(u.get("n_oov", 0) for u in per_utt), n_tokens=len(rows),
                share_after_pause_of_initial=round(sum(r["after_pause"] for r in rows) / max(1, sum(r["position"] == "initial" for r in rows)), 3),
                by_category=cats, agreement_autovot_vs_landmark_a=agree,
                measure_fail=dict(autovot=sum(1 for r in rows if r.get("vot_autovot_ms") is None),
                                  landmark_a=sum(1 for r in rows if r["vot_landmark_ms"] is None),
                                  landmark_b=sum(1 for r in rows if r["vot_landmark_b_ms"] is None),
                                  landmark_a_fail_reasons={k: sum(1 for r in rows if r["landmark_fail"] == k) for k in ("no_burst", "no_voicing")}),
                prevoiced_by_category={c: sum(r["prevoiced"] for r in rows if r["category"] == c) for c in ("lenis", "aspirated", "fortis")},
                jitter_pm20ms=jit, f0_window_compare=f0cmp, f0_missing=nmiss,
                octave_fixed_tokens=sum(r["octave_fixed"] for r in rows),
                note="연기 시험. 화자당 1발화라 화자 z 정규화는 하지 않았다(F0 는 화자 중앙값 대비 반음). 수치는 파이프라인 확인용이며 분포 결론에 쓰지 않는다.")
    json.dump(summ, open(os.path.join(OUT, "smoke_summary.json"), "w"), ensure_ascii=False, indent=1)
    cols = ["token_id", "speaker", "sex", "phone", "category", "voiced_allophone", "position", "after_pause", "mfa_stop_ms",
            "mfa_start", "mfa_vowel_start", "burst_a", "onset_a", "burst_autovot", "vot_autovot_ms", "vot_autovot15_ms", "vot_landmark_ms", "vot_landmark_b_ms", "landmark_fail", "prevoiced",
            "f0_onset_w1_hz", "f0_onset_w2_hz", "f0_mid_hz", "octave_fixed", "spk_f0_floor", "spk_f0_ceiling", "spk_f0_median",
            "vot_landmark_jit", "vot_autovot_jit"]
    with open(os.path.join(OUT, "tokens_smoke.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k in ("vot_landmark_jit", "vot_autovot_jit"):
                r[k] = json.dumps(r.get(k))
            w.writerow(r)
    print(json.dumps({k: summ[k] for k in ("n_aligned", "align_success_rate", "n_tokens", "share_after_pause_of_initial", "measure_fail", "agreement_autovot_vs_landmark_a")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
