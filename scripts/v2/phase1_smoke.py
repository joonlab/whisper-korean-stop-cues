"""V1 연기 시험(turn 101) — dev 한 층(기본 wl3 clean) 40발화로 정렬 4방식·표면 라벨·Kiwi 대조·RQ2 3자 짝짓기를 돌린다.

결과(원문 없음): results/v2/phase1/smoke/<층>_<표본>/{smoke_summary.json, confusions_smoke.csv}
원문 예시(내부용): data/cache/v2_phase1_smoke/<층>_<표본>/examples.jsonl
재현: .venv/bin/python scripts/v2/phase1_smoke.py --layer wl3 --noise clean --n-per-dataset 20 --seed 101
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_lib as L  # noqa: E402

ROOT = L.ROOT
sys.path.insert(0, os.path.join(ROOT, "src"))
from stats.errtype import Typer  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

METHODS = {"A_syl_lev": L.align_lev, "B_jamo_lev": L.align_jamo, "C_syl_w": L.align_weighted}
SERIES_CLASSES = ("series_onset", "series_onset+coda")


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", default="wl3")
    ap.add_argument("--noise", default="clean")
    ap.add_argument("--n-per-dataset", type=int, default=20)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--llm", default="g38f")
    ap.add_argument("--until-series", type=int, default=0,
                    help=">0 이면 표본 대신 dev 전체를 무작위 순서로 훑다가 계열 혼동(C)이 이 수에 닿으면 멈춘다(예시 확인용 패스)")
    a = ap.parse_args()
    lay = f"{a.layer}|{a.noise}"

    man = {d["id"]: d for d in jl(os.path.join(ROOT, "data", "manifest.jsonl"))}
    hyp = {d["id"]: d["hyp"] for d in jl(os.path.join(ROOT, "stt", a.layer, a.noise, "hyp.jsonl"))}
    runs = {}
    for c, name in (("C0", f"C0_raw__{a.layer}__{a.noise}__none"), ("C2", f"C2_llm_all__{a.layer}__{a.noise}__{a.llm}"),
                    ("C5", f"C5_route_jev__{a.layer}__{a.noise}__{a.llm}"), ("C6", f"C6_route_ling_jev__{a.layer}__{a.noise}__{a.llm}")):
        runs[c] = {d["id"]: d["out"] for d in jl(os.path.join(ROOT, "results", "runs", name + ".jsonl")) if d.get("split") == "dev"}
    # C5·C6 는 test 에만 출력이 있다(라우팅은 test 에서만 돌았다) → dev 연기 시험에서는 빠진다
    runs = {c: v for c, v in runs.items() if v}
    rng = random.Random(a.seed)
    sample = []
    for ds in ("zeroth", "fleurs"):
        ids = sorted(i for i, d in man.items() if d["split"] == "dev" and d["dataset"] == ds and i in hyp
                     and all(i in runs[c] for c in runs))
        sample += rng.sample(ids, len(ids) if a.until_series else a.n_per_dataset)
    if a.until_series:
        rng.shuffle(sample)

    typer = Typer()
    mfa = L.load_mfa_dict()
    agg = {m: Counter() for m in list(METHODS) + ["D_eoj_syl_w"]}
    den = Counter()
    opp = Counter()          # (기준, 범주, 위치) → 기회 수
    conf_cnt = Counter()     # (기준, ref범주→hyp범주, 위치)
    surf_cls = Counter()
    voiced = Counter()
    kiwi_x = Counter()
    mfa_cmp = Counter()
    voice_cmp = Counter()
    agree = Counter()
    rq2 = {c: Counter() for c in ("C2", "C5", "C6") if c in runs}
    rows, examples = [], []

    processed = []
    for uid in sample:
        if a.until_series and sum(agg["C_syl_w"][k] for k in SERIES_CLASSES) >= a.until_series:
            break
        processed.append(uid)
        ds = man[uid]["dataset"]
        rn, hn = L.normalize(man[uid]["ref"]), L.normalize(hyp[uid])
        ru, hu = L.units(rn), L.units(hn)
        r = "".join(u[0] for u in ru)
        h = "".join(u[0] for u in hu)
        den["D1_lev_with_space"] += Levenshtein.distance(rn, hn)
        den["D2_lev_nospace"] += Levenshtein.distance(r, h)
        den["n_ref_chars_with_space"] += len(rn)
        den["n_ref_syll"] += len(r)
        ops_by = {m: f(r, h) for m, f in METHODS.items()}
        ops_by["D_eoj_syl_w"] = L.align_eoj_then_syl(rn, hn, typer)
        # D3: 한글 아닌 글자가 끼지 않은 편집만(C 정렬 기준)
        d3 = 0
        for op, i, j in ops_by["C_syl_w"]:
            if op == "eq":
                continue
            chars = ([r[i]] if i is not None and op != "ins" else []) + ([h[j]] if j is not None and op != "del" else [])
            if all(L.is_hangul(c) for c in chars):
                d3 += 1
        den["D3_nospace_hangul_only"] += d3
        den["C_ops_total"] += sum(op != "eq" for op, _, _ in ops_by["C_syl_w"])

        sr, sh = L.surface_syllables(rn), L.surface_syllables(hn)
        den["surf_ref_known"] += sum(x is not None for x in sr)
        # 기회: 정답 계열 초성(철자·표면) × 위치
        for i, (ch, _e, wi, _p) in enumerate(ru):
            pos = "initial" if wi else "medial"
            d = L.decompose(ch)
            if d and d[0] in L.SERIES:
                opp[("spelling", L.SERIES[d[0]][1], pos)] += 1
            if sr[i] and L.decompose(sr[i])[0] in L.SERIES:
                opp[("surface", L.SERIES[L.decompose(sr[i])[0]][1], pos)] += 1

        et, lead, _ = typer.eojeol_types(rn, hn)
        cls_by = {}
        for m, ops in ops_by.items():
            pm, ins = L.pairs_from_ops(ops)
            agg[m]["insertion"] += ins
            cls_by[m] = {}
            for i, j in pm.items():
                hc = None if j is None else h[j]
                if hc == r[i]:
                    continue
                c = L.classify_pair(r[i], hc)
                agg[m][c["error_class"]] += 1
                cls_by[m][i] = (c, j)
        # 방법 간 일치: 어느 방법이든 계열 혼동이라 한 정답 위치
        anyser = {i for m in cls_by for i, (c, _) in cls_by[m].items() if c["error_class"] in SERIES_CLASSES}
        for i in anyser:
            sig = tuple(m for m in cls_by if i in cls_by[m] and cls_by[m][i][0]["error_class"] in SERIES_CLASSES)
            agree[" & ".join(sig)] += 1

        # 주 방법 C 로 세부 집계
        for i, (c, j) in cls_by["C_syl_w"].items():
            pos = "initial" if ru[i][2] else "medial"
            ec = c["error_class"]
            surf = ""
            if ec in SERIES_CLASSES:
                conf_cnt[("spelling", f"{c['ref_cat']}->{c['hyp_cat']}", pos)] += 1
                a_, b_ = sr[i], (sh[j] if j is not None else None)
                if a_ is None or b_ is None:
                    surf = "unknown"
                else:
                    oa, ob = L.decompose(a_)[0], L.decompose(b_)[0]
                    surf = "orthographic" if oa == ob else "acoustic"
                    if surf == "acoustic" and oa in L.SERIES and ob in L.SERIES:
                        conf_cnt[("surface", f"{L.SERIES[oa][1]}->{L.SERIES[ob][1]}", pos)] += 1
                surf_cls[surf] += 1
                if c["ref_cat"] == "lenis" and sr[i]:
                    voiced[L.voiced_context(ru, sr, i)] += 1
                kiwi_x[(ec, et[ru[i][1]])] += 1
                examples.append({"id": uid, "dataset": ds, "pos": pos, "ref_syl": r[i], "hyp_syl": h[j],
                                 "ref_eojeol": rn.split()[ru[i][1]], "hyp_eojeol": hn.split()[hu[j][1]] if j is not None else "",
                                 "surf_ref": sr[i], "surf_hyp": sh[j], "surface_class": surf,
                                 "kiwi_type": et[ru[i][1]], "other_methods": [m for m in cls_by if m != "C_syl_w" and i in cls_by[m]
                                                                               and cls_by[m][i][0]["error_class"] in SERIES_CLASSES]})
            rows.append({"layer": lay, "dataset": ds, "ref_syllable": r[i], "hyp_syllable": h[j] if j is not None else "",
                         "error_class": ec, "position": pos, "method": "C_syl_w", "surface_class": surf,
                         "kiwi_type": et[ru[i][1]], "utt_id": uid})
        # MFA 사전 대조(정답 어절 중 사전에 있는 것만)
        for k, w in enumerate(rn.split()):
            if w in mfa:
                st = sum(len(x) for x in rn.split()[:k])
                sw = sr[st:st + len(w)]
                if any(x is None for x in sw):
                    continue
                gm, mm = L.g2p_onset_cats("".join(sw)), L.mfa_onset_cats(mfa[w])
                mfa_cmp["words"] += 1
                mfa_cmp["agree" if gm == mm else ("long_marked" if any("_long" in x for x in mm) else "disagree")] += 1
                # 유성화 규칙(어절 안 평파열·파찰음, 앞 표면 종성 없음/공명음 → 유성) vs MFA 사전 이음 기호
                rule = []
                for q in range(1, len(sw)):
                    o = L.decompose(sw[q])[0]
                    if o in L.SERIES and L.SERIES[o][1] == "lenis" and o not in ("ㅅ",):
                        rule.append(L.decompose(sw[q - 1])[2] in L.SONORANT_CODA)
                mv = L.mfa_lenis_voicing(mfa[w])
                if len(rule) == len(mv):
                    for x, y in zip(rule, mv):
                        voice_cmp[f"rule_{'voiced' if x else 'voiceless'}|mfa_{'voiced' if y else 'voiceless'}"] += 1
                else:
                    voice_cmp["len_mismatch_words"] += 1
            mfa_cmp["ref_eojeols"] += 1

        # RQ2: 정답 위치 기준 3자 짝짓기(C 정렬)
        c0cls = {i: c["error_class"] for i, (c, _) in cls_by["C_syl_w"].items()}
        for cond in rq2:
            on = L.normalize(runs[cond][uid])
            o = "".join(u[0] for u in L.units(on))
            pm, _ = L.pairs_from_ops(L.align_weighted(r, o))
            for i in range(len(r)):
                j = pm.get(i)
                oc = None if j is None else o[j]
                c1 = c0cls.get(i)
                c2 = None if oc == r[i] else L.classify_pair(r[i], oc)["error_class"]
                s1, s2 = c1 in SERIES_CLASSES, c2 in SERIES_CLASSES
                if s1 and c2 is None:
                    rq2[cond]["fixed"] += 1
                elif s1 and s2:
                    rq2[cond]["kept"] += 1
                elif s1:
                    rq2[cond]["changed_to_other_error"] += 1
                elif s2:
                    rq2[cond]["new" if c1 is None else "new_from_other_error"] += 1

    # 저장
    sample = processed
    tag = f"{a.layer}_{a.noise}" + (f"_until{a.until_series}" if a.until_series else f"_n{a.n_per_dataset}x2")
    out_dir = os.path.join(ROOT, "results", "v2", "phase1", "smoke", tag)
    cache = os.path.join(ROOT, "data", "cache", "v2_phase1_smoke", tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(out_dir, "confusions_smoke.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(cache, "examples.jsonl"), "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    ser = {m: sum(agg[m][k] for k in SERIES_CLASSES) for m in agg}
    share = {m: {k: (ser[m] / den[k] if den[k] else None) for k in ("D1_lev_with_space", "D2_lev_nospace", "D3_nospace_hangul_only")}
             for m in agg}
    acoustic = surf_cls["acoustic"]
    git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    summ = {
        "layer": lay, "split": "dev", "n_utt": len(sample), "n_by_dataset": dict(Counter(man[i]["dataset"] for i in sample)),
        "sample_ids": sample, "c0_raw_equals_stt_hyp": sum(runs["C0"][i] == hyp[i] for i in sample),
        "sampling": ("dev 전체 무작위 순서, 계열 혼동 %d건에서 멈춤 — 비율 추정용 아님(정지 규칙)" % a.until_series) if a.until_series
                    else "dataset 별 무작위 %d발화(seed %d)" % (a.n_per_dataset, a.seed),
        "denominators": dict(den),
        "class_counts_by_method": {m: dict(agg[m]) for m in agg},
        "series_confusions_by_method": ser, "share_by_method_and_denominator": share,
        "method_agreement_on_series_positions": dict(agree),
        "spelling_vs_surface_C": dict(surf_cls),
        "share_acoustic_only_C": {k: (acoustic / den[k] if den[k] else None) for k in ("D1_lev_with_space", "D2_lev_nospace")},
        "lenis_confusion_voicing_context_C": dict(voiced),
        "opportunities": {"|".join(k): v for k, v in sorted(opp.items())},
        "confusions_by_cat_pos": {"|".join(k): v for k, v in sorted(conf_cnt.items())},
        "kiwi_crosstab_C": {"|".join(k): v for k, v in sorted(kiwi_x.items())},
        "mfa_dict_vs_g2pk2": dict(mfa_cmp),
        "voicing_rule_vs_mfa_dict_word_internal": dict(voice_cmp),
        "rq2_three_way_C": {c: dict(v) for c, v in rq2.items()}, "rq2_llm": a.llm, "rq2_conditions_available_on_dev": sorted(rq2),
        "tools": {"g2pk2": "0.0.3", "python-mecab-ko": "1.3.7", "rapidfuzz": __import__("rapidfuzz").__version__,
                  "textnorm_sha256_prefix": "e0d4fb15"},
        "command": "./.venv/bin/python "
                   "scripts/v2/phase1_smoke.py " + " ".join(sys.argv[1:]),
        "git_commit": git,
    }
    with open(os.path.join(out_dir, "smoke_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summ[k] for k in ("n_utt", "denominators", "series_confusions_by_method", "share_by_method_and_denominator",
                                           "method_agreement_on_series_positions", "spelling_vs_surface_C",
                                           "lenis_confusion_voicing_context_C", "mfa_dict_vs_g2pk2", "voicing_rule_vs_mfa_dict_word_internal", "rq2_three_way_C",
                                           "c0_raw_equals_stt_hyp")}, ensure_ascii=False, indent=1))
    print("class_counts C:", dict(agg["C_syl_w"]))
    print("class_counts A:", dict(agg["A_syl_lev"]))


if __name__ == "__main__":
    main()
