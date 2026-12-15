"""V1 본 계산(turn 102) — 양성 대조 · dev 탐색(표기 관행 목록용) · 4층 × dev·test 진단과 RQ2.

재현(작업 폴더에서):
  .venv/bin/python -W ignore scripts/v2/phase1_run.py pc        # 양성 대조 → results/v2/phase1/positive_control.json
  .venv/bin/python -W ignore scripts/v2/phase1_run.py explore   # dev 계열 혼동 맥락(원문, git 제외) → data/cache/v2_phase1/
  .venv/bin/python -W ignore scripts/v2/phase1_run.py main      # dev → test 순서로 confusions.csv · summary.json
  .venv/bin/python -W ignore scripts/v2/phase1_run.py all       # pc + main

정렬(주, 양성 대조로 고름 — decisions.md V1-P4): E = 공백 포함 문자열에서 (Levenshtein, 자모 유사도) 사전식 최소.
연산 수가 M1 CER 분자(D1)와 같으므로 error_class 합 = D1 이다(summary.json d1_reconciliation 에서 발화마다 검사).
"""
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_lib as L  # noqa: E402

ROOT = L.ROOT
sys.path.insert(0, os.path.join(ROOT, "src"))
from stats.errtype import Typer  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

OUT = os.path.join(ROOT, "results", "v2", "phase1")
CACHE = os.path.join(ROOT, "data", "cache", "v2_phase1")
LAYERS = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]
LLMS = ("g38f", "g35fl")
SERIES_CLASSES = ("series_onset", "series_onset+coda")
CATS = ("lenis", "aspirated", "fortis")
FAMILIES = {"series": SERIES_CLASSES, "coda": ("coda_diff", "coda_neutral"), "vowel": ("vowel",)}
CONV_PATH = os.path.join(OUT, "spelling_conventions.json")
B = 10000


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- 메타데이터
def load_meta():
    man = {d["id"]: d for d in jl(os.path.join(ROOT, "data", "manifest.jsonl"))}
    sex = {}
    # Zeroth: AUDIO_INFO 의 SPEAKERID·SEX 열만 읽는다(NAME 열은 읽지 않는다)
    with open(os.path.join(ROOT, "data", "raw", "openslr_slr40", "AUDIO_INFO"), encoding="utf-8") as f:
        head = f.readline().strip().split("|")
        ki, ks = head.index("SPEAKERID"), head.index("SEX")
        spk_sex = {}
        for line in f:
            c = line.rstrip("\n").split("|")
            if len(c) > max(ki, ks):
                spk_sex[c[ki].strip()] = c[ks].strip().lower()
    # FLEURS: TSV 2열 파일명, 7열 성별
    fl_sex = {}
    for sp in ("dev", "test"):
        p = os.path.join(ROOT, "data", "raw", "google__fleurs", "data", "ko_kr", f"{sp}.tsv")
        for line in open(p, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) >= 7:
                fl_sex[f"{sp}/{c[1]}"] = {"MALE": "m", "FEMALE": "f"}.get(c[6].strip().upper(), "other")
    for i, d in man.items():
        if d["dataset"] == "zeroth":
            sex[i] = spk_sex.get(str(d["speaker"]).split(":")[-1], "unknown")
        else:
            sex[i] = fl_sex.get(d["source_id"], "unknown")
    return man, sex


def cluster_of(d):
    return d["speaker"] if d["dataset"] == "zeroth" else d["id"]


# ---------------------------------------------------------------- 표기 관행
def load_conventions():
    if not os.path.isfile(CONV_PATH):
        return []
    return json.load(open(CONV_PATH, encoding="utf-8"))["entries"]


def is_convention(conv, ref_word, k, hyp_char):
    """정답 어절의 k 번째 글자 혼동이 표기 관행 항목(정답 쪽 표기 ref → 표준 std)에 해당하는가."""
    for e in conv:
        r, s = e["ref"], e["std"]
        st = ref_word.find(r)
        while st != -1:
            if st <= k < st + len(r) and s[k - st] == hyp_char:
                return True
            st = ref_word.find(r, st + 1)
    return False


# ---------------------------------------------------------------- 발화 하나 분석(E)
_SURF = {}


def surf(text):
    if text not in _SURF:
        _SURF[text] = L.surface_map(text)
    return _SURF[text]


def states_E(rn, hn):
    """→ (정답 글자 색인(공백 제외) → error_class, 정답 위치 오류 표시 Counter). RQ2 용, 정렬 한 번."""
    st, mk = {}, Counter()
    for op, i, j in L.align_lex(rn, hn):
        if op == "sub" and rn[i] != " ":
            st[i] = L.classify_op("sub", rn[i], hn[j])["error_class"]
        elif op == "del" and rn[i] != " ":
            st[i] = "deletion"
        if op in ("sub", "del"):
            mk[("c", i)] += 1
        elif op == "ins":
            mk[("g", i)] += 1
    return st, mk


def analyze_utt(rn, hn, conv, typer, mfa, want_rows=True):
    ops = L.align_lex(rn, hn)
    pos = L.char_positions(rn)
    words = rn.split(" ")
    d1 = Levenshtein.distance(rn, hn)
    rec = Counter()
    rec["D1"] = d1
    rec["N"] = len(rn)
    rec["D2"] = Levenshtein.distance(rn.replace(" ", ""), hn.replace(" ", ""))
    et, _lead, _ = typer.eojeol_types(rn, hn)
    sr = surf(rn)
    sh = None
    rows, series = [], []
    cls_by_ref = {}
    eq_ref = {i for op, i, _j in ops if op == "eq"}
    ins_gap = {i for op, i, _j in ops if op == "ins"}
    for op, i, j in ops:
        if op == "eq":
            continue
        rc = rn[i] if op != "ins" else ""
        hc = hn[j] if op != "del" else ""
        c = L.classify_op(op, rc, hc)
        ec = c["error_class"]
        rec["cls:" + ec] += 1
        if op == "ins":
            p, kt = "gap", (et[pos[i - 1][0]] if i > 0 else "lead")
        elif rc == " ":
            p, kt = "space", et[pos[i][0]]
        else:
            p, kt = ("initial" if pos[i][1] else "medial"), et[pos[i][0]]
        sclass = ""
        if ec in SERIES_CLASSES or ec == "series_onset+vowel":
            if sh is None:
                sh = surf(hn)
            a_, b_ = sr[i], sh[j]
            if a_ is None or b_ is None:
                sclass = "unknown"
            else:
                sclass = "orthographic" if L.decompose(a_)[0] == L.decompose(b_)[0] else "acoustic"
            w = words[pos[i][0]]
            k = i - sum(len(x) + 1 for x in words[:pos[i][0]])
            if conv and is_convention(conv, w, k, hc):
                sclass = "ref_convention"
            if ec in SERIES_CLASSES:
                rec["ser"] += 1
                rec["ser_" + sclass] += 1
                rec[f"conf:spelling|{c['ref_cat']}|{p}"] += 1
                if sclass == "acoustic":
                    sa, sb = L.onset_cat(a_), L.onset_cat(b_)
                    if sa and sb:
                        rec[f"conf:surface|{sa[1]}|{p}"] += 1
                        if sa[1] == "lenis" and p == "medial" and _voiced_site(sr, i):
                            rec["conf:voiced_site"] += 1
                if c.get("pure"):
                    rec["ser_pure"] += 1
                # 고립 혼동: 앞뒤 정답 글자가 맞고(없으면 통과) 양옆 틈에 삽입이 없다 — 낱말 통째 대치 안의 짝과 구별
                iso = ((i - 1 < 0 or i - 1 in eq_ref) and (i + 1 >= len(rn) or i + 1 in eq_ref)
                       and i not in ins_gap and i + 1 not in ins_gap)
                if iso:
                    rec["ser_isolated"] += 1
                series.append({"i": i, "j": j, "ref": rc, "hyp": hc, "series": c["series"], "ref_cat": c["ref_cat"],
                               "hyp_cat": c["hyp_cat"], "pos": p, "surface": sclass, "kiwi": kt,
                               "ref_word": w, "hyp_word": _word_at(hn, j)})
            else:
                rec["ser_vowel"] += 1
        if op in ("sub", "del") and rc != " ":
            cls_by_ref[i] = ec
        if want_rows:
            rows.append({"ref_syllable": rc, "hyp_syllable": hc, "error_class": ec, "position": p,
                         "series": c.get("series", ""), "ref_category": c.get("ref_cat", ""),
                         "hyp_category": c.get("hyp_cat", ""), "surface_class": sclass, "kiwi_type": kt})
    assert sum(v for k, v in rec.items() if k.startswith("cls:")) == d1, (rn, hn)
    # 기회
    for i, ch in enumerate(rn):
        if ch == " " or not L.is_hangul(ch):
            continue
        p = "initial" if pos[i][1] else "medial"
        rec["syl"] += 1
        oc = L.onset_cat(ch)
        if oc:
            rec[f"opp:spelling|{oc[1]}|{p}"] += 1
        if L.decompose(ch)[2]:
            rec["opp:coda"] += 1
        if sr[i]:
            so = L.onset_cat(sr[i])
            if so:
                rec[f"opp:surface|{so[1]}|{p}"] += 1
                if so[1] == "lenis" and p == "medial" and _voiced_site(sr, i):
                    rec["opp:voiced_site"] += 1
            rec["surf_known"] += 1
    # MFA 사전 판(덮이는 어절만): 정답 쪽 표면 범주를 MFA 기호로
    for s in series:
        w = s["ref_word"]
        if w in mfa:
            rec["mfa_covered_ser"] += 1
            mc = _mfa_cat_at(w, rn, s["i"], sr, mfa)
            hw = s["hyp_word"]
            hcat = None
            if hw in mfa and sh is not None:
                hcat = _mfa_cat_at(hw, hn, s["j"], sh, mfa)
            if mc is None or hcat is None:
                rec["mfa_ser_unknown"] += 1
            else:
                rec["mfa_ser_" + ("orthographic" if mc == hcat else "acoustic")] += 1
    return rec, rows, series, cls_by_ref, et


def _voiced_site(sr, i):
    prev = sr[i - 1] if i > 0 else None
    return prev is not None and prev != " " and L.decompose(prev) is not None and L.decompose(prev)[2] in L.SONORANT_CODA


def _word_at(text, j):
    s = text.rfind(" ", 0, j) + 1
    e = text.find(" ", j)
    return text[s:e if e != -1 else len(text)]


def _mfa_cat_at(word, text, idx, smap, mfa):
    """text 의 idx 글자가 속한 어절 word 에서, 그 글자의 계열 초성 MFA 범주(열 길이가 맞을 때만)."""
    st = text.rfind(" ", 0, idx) + 1
    sw = smap[st:st + len(word)]
    if any(x is None for x in sw):
        return None
    ks = [q for q, c in enumerate(sw) if L.onset_cat(c)]
    mc = L.mfa_onset_cats(mfa[word])
    if len(ks) != len(mc) or (idx - st) not in ks:
        return None
    return mc[ks.index(idx - st)].replace("_long", "")


# ---------------------------------------------------------------- 다른 정렬(민감도·양성 대조)
def series_positions(method, rn, hn):
    """→ {정답 공백포함 색인: hyp 글자} 계열 혼동(주 분자) 위치."""
    out = {}
    if method == "E":
        for op, i, j in L.align_lex(rn, hn):
            if op == "sub" and rn[i] != " " and hn[j] != " ":
                if L.classify_pair(rn[i], hn[j])["error_class"] in SERIES_CLASSES:
                    out[i] = hn[j]
        return out
    r, h = rn.replace(" ", ""), hn.replace(" ", "")
    full = [k for k, ch in enumerate(rn) if ch != " "]
    ops = L.align_weighted(r, h) if method == "C" else L.align_lev(r, h)
    for op, i, j in ops:
        if op == "sub" and L.classify_pair(r[i], h[j])["error_class"] in SERIES_CLASSES:
            out[full[i]] = h[j]
    return out


# ---------------------------------------------------------------- 양성 대조
def compose(on, vo, co):
    return chr(0xAC00 + (L.ONSETS.index(on) * 21 + L.VOWELS.index(vo)) * 28 + L.CODAS.index(co))


SER_MEMBERS = defaultdict(list)
for _o, (_s, _c) in L.SERIES.items():
    SER_MEMBERS[_s].append(_o)


def plant(ch, rng):
    on, vo, co = L.decompose(ch)
    s = L.SERIES[on][0]
    new = rng.choice([o for o in SER_MEMBERS[s] if o != on])
    return compose(new, vo, co)


def synth(rn, p, rng, pool):
    """정답에 계열 혼동을 심고(초성 있는 음절의 약 1/12, 최소 1) 삭제·삽입·띄어쓰기·비계열 대치 소음을 p 비율로 섞는다.
    → (가설, 심은 것 {정답 색인: (가설 글자, 계열, 위치, 이웃소음?)})"""
    cands = [i for i, c in enumerate(rn) if L.is_hangul(c) and L.onset_cat(c)]
    if not cands:
        return None, {}
    m = max(1, len(cands) // 12)
    pl = set(rng.sample(cands, min(m, len(cands))))
    pos = L.char_positions(rn)
    out, noise_at, planted = [], set(), {}
    for i, ch in enumerate(rn):
        if i in pl:
            nc = plant(ch, rng)
            out.append(nc)
            planted[i] = nc
            # 심은 자리 바로 뒤 삽입은 허용(아래 일반 소음 규칙)
            if rng.random() < p * 0.3:
                out.append(rng.choice(pool))
                noise_at.add(i)
            continue
        x = rng.random()
        if x < p * 0.3:          # 삭제(공백이면 어절 붙임)
            noise_at.add(i)
            continue
        if x < p * 0.55:         # 그대로 두고 뒤에 무작위 음절 삽입
            out.append(ch)
            out.append(rng.choice(pool))
            noise_at.add(i)
            continue
        if x < p * 0.8 and ch != " " and i + 1 < len(rn) and rn[i + 1] != " ":  # 띄어쓰기 추가
            out.append(ch)
            out.append(" ")
            noise_at.add(i)
            continue
        if x < p and L.is_hangul(ch):  # 모음을 바꾼 대치(계열 혼동이 아님)
            on, vo, co = L.decompose(ch)
            out.append(compose(on, rng.choice([v for v in L.VOWELS if v != vo]), co))
            noise_at.add(i)
            continue
        out.append(ch)
    hyp = " ".join("".join(out).split())
    info = {}
    for i, nc in planted.items():
        near = any(k in noise_at for k in (i - 1, i, i + 1))
        info[i] = (nc, L.SERIES[L.decompose(rn[i])[0]][0], "initial" if pos[i][1] else "medial", near)
    return hyp, info


def score(found, planted):
    """found {i: hyp글자}, planted {i: (글자, 계열, 위치, near)} → 맞음 집합."""
    return {i for i, h in found.items() if i in planted and h == planted[i][0]}


def positive_control(man):
    t0 = time.time()
    dev = sorted(i for i, d in man.items() if d["split"] == "dev")
    refs = {i: L.normalize(man[i]["ref"]) for i in dev}
    pool = [c for i in dev for c in refs[i] if L.is_hangul(c)]
    res = {"design": {
        "P_a": "dev 정답 426발화에 계열 혼동을 심은 합성 가설(초성 있는 음절의 1/12, 최소 1; 같은 계열 다른 범주, 모음·종성 유지) + "
               "소음 p(삭제 0.3p · 뒤 삽입 0.25p · 띄어쓰기 0.25p · 모음 바꾼 대치 0.2p, 삽입 음절은 dev 정답 음절 분포에서). "
               "참값이 전부 알려져 있어 재현율·정밀도를 둘 다 낸다.",
        "P_b": "층마다 dev C0 실제 가설에서, E 정렬로 정답과 같은 음절인 자리 중 계열 초성 자리를 발화당 최대 2개 골라 가설 쪽 초성을 바꾼다. "
               "재현율 = 심은 것을 찾은 비율, 새 오탐 = 심기 전에는 계열 혼동이 아니던 다른 자리에서 새로 잡힌 수.",
        "seed": 102}, "P_a": {}, "P_b": {}}
    for p in (0.0, 0.1, 0.2):
        rng = random.Random(102 + int(p * 100))
        stat = {m: Counter() for m in "ECA"}
        by = {m: Counter() for m in "ECA"}
        for uid in dev:
            hyp, info = synth(refs[uid], p, rng, pool)
            if hyp is None:
                continue
            cer_edits = Levenshtein.distance(refs[uid], hyp)
            for m in "ECA":
                f = series_positions(m, refs[uid], hyp)
                ok = score(f, info)
                stat[m]["planted"] += len(info)
                stat[m]["found"] += len(f)
                stat[m]["hit"] += len(ok)
                stat[m]["d1"] += cer_edits
                for i, (nc, s, ps, near) in info.items():
                    for key in (f"series={s}", f"pos={ps}", f"near_noise={near}"):
                        by[m][key + "|n"] += 1
                        by[m][key + "|hit"] += i in ok
        res["P_a"][f"p={p}"] = {m: {"planted": stat[m]["planted"], "found": stat[m]["found"], "hit": stat[m]["hit"],
                                    "recall": stat[m]["hit"] / stat[m]["planted"],
                                    "precision": stat[m]["hit"] / stat[m]["found"] if stat[m]["found"] else None,
                                    "synthetic_cer_edits": stat[m]["d1"],
                                    "recall_by": {k[:-2]: by[m][k[:-2] + "|hit"] / by[m][k] for k in sorted(by[m]) if k.endswith("|n")},
                                    "n_by": {k[:-2]: by[m][k] for k in sorted(by[m]) if k.endswith("|n")}}
                                for m in "ECA"}
    for eng, noise in LAYERS:
        lay = f"{eng}|{noise}"
        hyp = {d["id"]: d["hyp"] for d in jl(os.path.join(ROOT, "stt", eng, noise, "hyp.jsonl"))}
        rng = random.Random(1020 + LAYERS.index((eng, noise)))
        stat = {m: Counter() for m in "ECA"}
        by = {m: Counter() for m in "ECA"}
        for uid in dev:
            rn, hn = refs[uid], L.normalize(hyp[uid])
            ops = L.align_lex(rn, hn)
            eqs = [(i, j) for op, i, j in ops if op == "eq" and L.is_hangul(rn[i]) and L.onset_cat(rn[i])]
            if not eqs:
                continue
            ch = rng.sample(eqs, min(2, len(eqs)))
            hl = list(hn)
            info = {}
            pos = L.char_positions(rn)
            for i, j in ch:
                nc = plant(hn[j], rng)
                hl[j] = nc
                info[i] = (nc, L.SERIES[L.decompose(rn[i])[0]][0], "initial" if pos[i][1] else "medial", False)
            h2 = "".join(hl)
            for m in "ECA":
                before = series_positions(m, rn, hn)
                after = series_positions(m, rn, h2)
                ok = score(after, info)
                stat[m]["planted"] += len(info)
                stat[m]["hit"] += len(ok)
                stat[m]["new_false"] += len([i for i in after if i not in info and i not in before])
                stat[m]["lost_original"] += len([i for i in before if i not in after and i not in info])
                stat[m]["orig_found"] += len(before)
                for i, (nc, s, ps, _n) in info.items():
                    for key in (f"series={s}", f"pos={ps}"):
                        by[m][key + "|n"] += 1
                        by[m][key + "|hit"] += i in ok
        res["P_b"][lay] = {m: {**dict(stat[m]), "recall": stat[m]["hit"] / stat[m]["planted"],
                               "recall_by": {k[:-2]: by[m][k[:-2] + "|hit"] / by[m][k] for k in sorted(by[m]) if k.endswith("|n")},
                               "n_by": {k[:-2]: by[m][k] for k in sorted(by[m]) if k.endswith("|n")}}
                           for m in "ECA"}
    # 선택 규칙(V1-P4, test 전 고정): E 의 재현율·정밀도가 P_a p=0.1 과 P_b noisy 두 층 평균에서 C 보다 2pp 넘게 낮지 않으면 E.
    pa = res["P_a"]["p=0.1"]
    pbn = [res["P_b"][f"{e}|noisy"] for e in ("wl3", "wl3t")]
    rec_E = np.mean([x["E"]["recall"] for x in pbn])
    rec_C = np.mean([x["C"]["recall"] for x in pbn])
    ok = (pa["E"]["recall"] >= pa["C"]["recall"] - 0.02 and (pa["E"]["precision"] or 0) >= (pa["C"]["precision"] or 0) - 0.02
          and rec_E >= rec_C - 0.02)
    res["selection"] = {"rule": "E 의 재현율·정밀도가 P_a(p=0.1)와 P_b(noisy 두 층 평균 재현율)에서 C 보다 2pp 넘게 낮지 않으면 E, 아니면 C",
                        "P_a_p0.1": {m: [pa[m]["recall"], pa[m]["precision"]] for m in "EC"},
                        "P_b_noisy_mean_recall": {"E": rec_E, "C": rec_C}, "chosen": "E" if ok else "C"}
    res["low_recall_conditions"] = [f"{k}:{m}:{kk}" for blk in ("P_a", "P_b") for k, v in res[blk].items() for m in ("E",)
                                    for kk, r in v[m]["recall_by"].items() if r < 0.9]
    res["seconds"] = round(time.time() - t0, 1)
    res["command"] = "./.venv/bin/python -W ignore scripts/v2/phase1_run.py pc"
    res["git_commit"] = git_head()
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "positive_control.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------- 탐색(표기 관행 목록용, dev 만)
def explore(man):
    typer, mfa = Typer(), L.load_mfa_dict()
    os.makedirs(CACHE, exist_ok=True)
    out = []
    for eng, noise in LAYERS:
        hyp = {d["id"]: d["hyp"] for d in jl(os.path.join(ROOT, "stt", eng, noise, "hyp.jsonl"))}
        for uid in sorted(i for i, d in man.items() if d["split"] == "dev"):
            rn, hn = L.normalize(man[uid]["ref"]), L.normalize(hyp[uid])
            _rec, _rows, series, _c, _e = analyze_utt(rn, hn, [], typer, mfa, want_rows=False)
            for s in series:
                out.append({"layer": f"{eng}|{noise}", "id": uid, **{k: s[k] for k in ("ref", "hyp", "ref_cat", "hyp_cat", "pos",
                                                                                       "surface", "kiwi", "ref_word", "hyp_word")}})
    with open(os.path.join(CACHE, "dev_series_examples.jsonl"), "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(len(out), "dev series confusions →", os.path.join(CACHE, "dev_series_examples.jsonl"))


# ---------------------------------------------------------------- 부트스트랩
def boot(recs, groups, pairs, seed=0):
    """recs: [(클러스터, 층위(데이터셋), Counter)] → {이름: [점추정, lo, hi, 분자, 분모]}.
    데이터셋 안에서 클러스터를 복원추출(층화). pairs: {이름: (분자키, 분모키)}."""
    keys = sorted({k for p in pairs.values() for k in p})
    by = defaultdict(lambda: defaultdict(lambda: np.zeros(len(keys))))
    for cl, st, rc in recs:
        v = by[st][cl]
        for q, k in enumerate(keys):
            v[q] += rc.get(k, 0)
    rng = np.random.default_rng(seed)
    tot = np.zeros(len(keys))
    bs = np.zeros((B, len(keys)))
    for st in sorted(by):
        M = np.array([by[st][c] for c in sorted(by[st])])
        n = len(M)
        tot += M.sum(0)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=B)
        bs += W @ M
    out = {}
    for name, (a, b) in pairs.items():
        ia, ib = keys.index(a), keys.index(b)
        den = bs[:, ib]
        r = np.where(den > 0, bs[:, ia] / np.where(den > 0, den, 1), np.nan)
        pt = tot[ia] / tot[ib] if tot[ib] else None
        lo, hi = (np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)) if np.isfinite(r).any() else (None, None)
        out[name] = {"est": pt, "lo": None if lo is None else float(lo), "hi": None if hi is None else float(hi),
                     "num": int(tot[ia]), "den": int(tot[ib])}
    return out


def ratio_pairs():
    p = {"share_of_char_errors": ("ser", "D1"), "share_incl_vowel_change": ("ser_any", "D1"),
         "share_acoustic_only": ("ser_acoustic", "D1"), "share_isolated": ("ser_isolated", "D1"), "share_nospace_D2": ("ser", "D2"),
         "ceiling_cer_reduction": ("ser", "N"), "cer": ("D1", "N"),
         "coda_diff_share": ("cls:coda_diff", "D1"), "coda_neutral_share": ("cls:coda_neutral", "D1"),
         "coda_diff_per_coda_opp": ("cls:coda_diff", "opp:coda"), "vowel_per_syl": ("cls:vowel", "syl"),
         "series_per_opp_spelling": ("ser", "opp:spelling|all|all"), "series_per_opp_surface_acoustic": ("ser_acoustic", "opp:surface|all|all"),
         "voiced_site_rate": ("conf:voiced_site", "opp:voiced_site")}
    for b in ("spelling", "surface"):
        for c in CATS:
            for ps in ("initial", "medial", "all"):
                p[f"rate|{b}|{c}|{ps}"] = (f"conf:{b}|{c}|{ps}", f"opp:{b}|{c}|{ps}")
    return p


def finish_rec(rc):
    rc["ser_any"] = rc["ser"] + rc["ser_vowel"]
    for b in ("spelling", "surface"):
        for c in CATS:
            for kind in ("conf", "opp"):
                rc[f"{kind}:{b}|{c}|all"] = rc[f"{kind}:{b}|{c}|initial"] + rc[f"{kind}:{b}|{c}|medial"]
        rc[f"opp:{b}|all|all"] = sum(rc[f"opp:{b}|{c}|all"] for c in CATS)
    return rc


# ---------------------------------------------------------------- 본 계산
def main_run(man, sex):
    t0 = time.time()
    conv = load_conventions()
    typer, mfa = Typer(), L.load_mfa_dict()
    runs_cache = {}

    def run(cond, eng, noise, llm):
        name = {"C2": f"C2_llm_all__{eng}__{noise}__{llm}", "C5": f"C5_route_jev__{eng}__{noise}__{llm}",
                "C6": f"C6_route_ling_jev__{eng}__{noise}__{llm}"}[cond]
        if name not in runs_cache:
            runs_cache[name] = {d["id"]: d["out"] for d in jl(os.path.join(ROOT, "results", "runs", name + ".jsonl"))}
        return runs_cache[name]

    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "confusions.csv")
    fields = ["layer", "dataset", "ref_syllable", "hyp_syllable", "error_class", "position", "split", "utt_id",
              "surface_class", "series", "ref_category", "hyp_category", "kiwi_type"]
    fcsv = open(csv_path, "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(fcsv, fieldnames=fields)
    wr.writeheader()
    allrec = []          # (layer, split, uid, Counter)
    rq2 = defaultdict(Counter)   # (layer, split, cond, llm) → 셈
    sens = defaultdict(Counter)
    recon = defaultdict(Counter)
    mism = 0
    order = []
    for split in ("dev", "test"):            # 분석 순서: dev 4층 → test 4층
        for eng, noise in LAYERS:
            lay = f"{eng}|{noise}"
            order.append(f"{split}:{lay}:{time.strftime('%H:%M:%S')}")
            hyp = {d["id"]: d["hyp"] for d in jl(os.path.join(ROOT, "stt", eng, noise, "hyp.jsonl"))}
            ids = sorted(i for i, d in man.items() if d["split"] == split)
            conds = [("C2", m) for m in LLMS] + ([("C5", m) for m in LLMS] + [("C6", m) for m in LLMS] if split == "test" else [])
            for uid in ids:
                d = man[uid]
                rn, hn = L.normalize(d["ref"]), L.normalize(hyp[uid])
                rec, rows, series, cls0, et = analyze_utt(rn, hn, conv, typer, mfa)
                finish_rec(rec)
                allrec.append((lay, split, uid, rec))
                for r in rows:
                    wr.writerow({"layer": lay, "dataset": d["dataset"], "split": split, "utt_id": uid, **r})
                k = (lay, split)
                recon[k]["D1"] += rec["D1"]
                for kk, v in rec.items():
                    if kk.startswith("cls:"):
                        recon[k][kk[4:]] += v
                for m in ("C", "A"):
                    sens[k]["ser_" + m] += len(series_positions(m, rn, hn))
                sens[k]["ser_E"] += rec["ser"]
                # RQ2
                pos = L.char_positions(rn)
                ser_by_i = {s["i"]: s for s in series}
                mk0 = states_E(rn, hn)[1] if conds else Counter()
                for cond, llm in conds:
                    on = L.normalize(run(cond, eng, noise, llm)[uid])
                    st, mk = states_E(rn, on)
                    c = rq2[(lay, split, cond, llm)]
                    c["n_utt"] += 1
                    for i in set(cls0) | set(st):
                        if rn[i] == " ":
                            continue
                        a, b = cls0.get(i), st.get(i)
                        kt = et[pos[i][0]]
                        for fam, members in FAMILIES.items():
                            ia, ib = a in members, b in members
                            if ia and b is None:
                                out = "fixed"
                            elif ia and ib:
                                out = "kept"
                            elif ia:
                                out = "changed_to_other_error"
                            elif ib and a is None:
                                out = "new"
                            elif ib:
                                out = "new_from_other_error"
                            else:
                                continue
                            c[f"{fam}|{out}"] += 1
                            c[f"{fam}|{out}|kiwi={kt}"] += 1
                            if fam == "series" and i in ser_by_i:
                                c[f"{fam}|{out}|surface={ser_by_i[i]['surface']}"] += 1
                    ks = set(mk0) | set(mk)
                    c["repair_all"] += sum(max(0, mk0[q] - mk[q]) for q in ks)
                    c["damage_all"] += sum(max(0, mk[q] - mk0[q]) for q in ks)
            print(f"{split} {lay} 끝 {time.time() - t0:.0f}s", flush=True)
    fcsv.close()
    for (lay, split), r in recon.items():
        tot = sum(v for k, v in r.items() if k != "D1")
        if tot != r["D1"]:
            mism += 1
    # 집계
    pairs = ratio_pairs()
    summ = {"by_layer": {}, "by_sex": {}, "zeroth_speakers": {}, "d1_reconciliation": {}, "sensitivity": {},
            "rq2_text_correction": {}, "coda": {}, "spelling_vs_surface": {}, "per_opportunity_rate": {},
            "share_of_char_errors": {}, "ceiling_cer_reduction_pp": {}}
    for split in ("dev", "test"):
        for eng, noise in LAYERS:
            lay = f"{eng}|{noise}"
            sub = [(cluster_of(man[u]), man[u]["dataset"], rc) for (l_, s_, u, rc) in allrec if l_ == lay and s_ == split]
            res = {"all": boot(sub, None, pairs)}
            for ds in ("zeroth", "fleurs"):
                res[ds] = boot([x for x in sub if x[1] == ds], None, pairs)
            key = f"{lay}|{split}"
            summ["by_layer"][key] = res
            summ["share_of_char_errors"][key] = {g: res[g]["share_of_char_errors"] for g in res}
            summ["ceiling_cer_reduction_pp"][key] = {g: {k2: (v * 100 if isinstance(v, float) else v)
                                                         for k2, v in res[g]["ceiling_cer_reduction"].items()} for g in res}
            summ["per_opportunity_rate"][key] = {g: {k2: v for k2, v in res[g].items() if k2.startswith("rate|") or k2.startswith("series_per_opp")
                                                     or k2 == "voiced_site_rate"} for g in res}
            summ["coda"][key] = {g: {k2: res[g][k2] for k2 in ("coda_diff_share", "coda_neutral_share", "coda_diff_per_coda_opp")} for g in res}
            tots = Counter()
            for (_c, _d, rc) in sub:
                tots.update(rc)
            summ["spelling_vs_surface"][key] = {
                "series_spelling": tots["ser"], "acoustic": tots["ser_acoustic"], "orthographic": tots["ser_orthographic"],
                "ref_convention": tots["ser_ref_convention"], "unknown": tots["ser_unknown"],
                "series_incl_vowel_change": tots["ser_any"], "series_isolated": tots["ser_isolated"],
                "opportunities_spelling": {c: tots[f"opp:spelling|{c}|all"] for c in CATS},
                "opportunities_surface": {c: tots[f"opp:surface|{c}|all"] for c in CATS},
                "surface_label_coverage": tots["surf_known"] / tots["syl"] if tots["syl"] else None,
                "mfa_dict_version": {"series_in_covered_words": tots["mfa_covered_ser"], "acoustic": tots["mfa_ser_acoustic"],
                                     "orthographic": tots["mfa_ser_orthographic"], "unknown": tots["mfa_ser_unknown"]}}
            sx = {}
            for g in ("m", "f"):
                gs = [(cluster_of(man[u]), man[u]["dataset"], rc) for (l_, s_, u, rc) in allrec
                      if l_ == lay and s_ == split and sex[u] == g]
                sx[g] = {k2: boot(gs, None, {k2: pairs[k2]})[k2] for k2 in ("share_of_char_errors", "ceiling_cer_reduction", "cer")}
                sx[g]["n_utt"] = len(gs)
            summ["by_sex"][key] = sx
            spk = defaultdict(Counter)
            for (l_, s_, u, rc) in allrec:
                if l_ == lay and s_ == split and man[u]["dataset"] == "zeroth":
                    spk[str(man[u]["speaker"])].update(rc)
                    spk[str(man[u]["speaker"])]["n_utt"] += 1
            summ["zeroth_speakers"][key] = {s: {"sex": next(sex[u] for u in man if str(man[u]["speaker"]) == s),
                                                "n_utt": c["n_utt"], "D1": c["D1"], "N": c["N"], "series": c["ser"],
                                                "acoustic": c["ser_acoustic"],
                                                "share": c["ser"] / c["D1"] if c["D1"] else None} for s, c in sorted(spk.items())}
            summ["d1_reconciliation"][key] = {**dict(recon[(lay, split)]),
                                              "sum_of_classes": sum(v for k2, v in recon[(lay, split)].items() if k2 != "D1")}
            summ["sensitivity"][key] = {"series_by_alignment": {m: sens[(lay, split)]["ser_" + m] for m in "ECA"},
                                        "share_D1_by_alignment": {m: sens[(lay, split)]["ser_" + m] / recon[(lay, split)]["D1"] for m in "ECA"},
                                        "share_D2": res["all"]["share_nospace_D2"], "share_incl_vowel": res["all"]["share_incl_vowel_change"],
                                        "share_acoustic": res["all"]["share_acoustic_only"]}
    for (lay, split, cond, llm), c in rq2.items():
        summ["rq2_text_correction"][f"{lay}|{split}|{cond}|{llm}"] = dict(sorted(c.items()))
    summ["d1_reconciliation_mismatch_groups"] = mism
    summ["d1_reconciliation_note"] = ("E 정렬은 공백 포함 Levenshtein 최소 편집 중 하나이므로 발화마다 유형 합 = D1 (analyze_utt 의 assert). "
                                      "turn 101 연기 시험의 C 정렬은 공백을 빼고 비용 2 대치를 삭제+삽입으로 쪼개 D1 과 어긋났다 "
                                      "(dev wl3 clean: D1 1,511 = 무공백 1,069 + 공백 몫 442, C 연산 1,296 = 1,069 + 쪼갠 몫 227).")
    summ["conventions"] = {"entries": len(conv), "file": "results/v2/phase1/spelling_conventions.json"}
    summ["analysis_order"] = order
    summ["clusters"] = "Zeroth 화자, FLEURS 발화. 데이터셋 안에서 층화 복원추출, B=10,000, numpy default_rng(0)"
    summ["definitions"] = {
        "series": "C0 정답·가설 대치 짝 중 초성이 같은 계열({ㄱㅋㄲ}{ㄷㅌㄸ}{ㅂㅍㅃ}{ㅈㅊㅉ}{ㅅㅆ}) 안에서 다르고 모음이 같은 것(종성은 달라도 됨)",
        "D1": "Σ Levenshtein(M3 정규화 ref, hyp), 공백 포함 = M1 CER 분자", "N": "Σ 정답 글자 수(공백 포함) = M1 CER 분모",
        "ceiling": "계열 혼동을 다 고쳤을 때 CER 감소(pp) = ser / N × 100",
        "surface": "g2pk2 0.0.3(한글 구간별) 표면 초성. acoustic=표면 초성도 다름, orthographic=표면 같음, ref_convention=표기 관행 목록, unknown=표면 없음",
        "voiced_site": "표면 평음 초성, 어중, 앞 음절 표면 종성 없음/공명음"}
    summ["kiwi_compare"] = kiwi_audit30()
    summ["seconds"] = round(time.time() - t0, 1)
    summ["command"] = ("./.venv/bin/python -W ignore "
                       "scripts/v2/phase1_run.py main")
    summ["git_commit"] = git_head()
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("summary.json", time.time() - t0)


def kiwi_audit30():
    """turn 049 의 Kiwi 30구역 판독(research/e6/TYPE_AUDIT30_t049.md · type_audit30_sample.json)을 새 분류로 다시 붙인다.
    원문은 싣지 않고 자모 패턴만."""
    smp = json.load(open(os.path.join(ROOT, "research", "e6", "type_audit30_sample.json"), encoding="utf-8"))
    verdict = {}
    for line in open(os.path.join(ROOT, "research", "e6", "TYPE_AUDIT30_t049.md"), encoding="utf-8"):
        m = re.match(r"\|\s*(\d+)\s*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|\s*([^|]+?)\s*\|", line)
        if m:
            verdict[int(m.group(1))] = m.group(2)
    out = []
    for k, s in enumerate(smp, 1):
        r, h = L.normalize(s["ref"]) if s["ref"] != "—" else "", L.normalize(s["hyp"])
        cl = Counter()
        pats = []
        for op, i, j in L.align_lex(r, h):
            if op == "eq":
                continue
            c = L.classify_op(op, r[i] if op != "ins" else "", h[j] if op != "del" else "")
            cl[c["error_class"]] += 1
            if op == "sub" and "ref_onset" in c:
                dr, dh = L.decompose(r[i]), L.decompose(h[j])
                pats.append("/".join(f"{x}→{y}" for x, y in zip(dr, dh) if x != y))
        out.append({"no": k, "layer": s["layer"], "kiwi_type": s["type"], "audit_t049": verdict.get(k, ""),
                    "new_classes": dict(cl), "jamo_patterns": pats[:4]})
    return {"source": "research/e6/TYPE_AUDIT30_t049.md (같은 30구역)", "rows": out}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    man, sex = load_meta()
    if cmd in ("pc", "all"):
        r = positive_control(man)
        print(json.dumps(r["selection"], ensure_ascii=False))
    if cmd == "explore":
        explore(man)
    if cmd in ("main", "all"):
        main_run(man, sex)


if __name__ == "__main__":
    main()
