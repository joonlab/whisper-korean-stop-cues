#!/usr/bin/env python3
"""RQ3 2차 지표: 자유 디코딩 (prereg/v2_phase3.md §5 마지막 항목, reports/phase3.md §12, D-V7-4). 실행 전 커밋.

사전 문서의 정의(그대로)
  - 자유 디코딩은 2차 지표다. 사전 확증 검정에 넣지 않는다.
  - 목표 음절의 초성 범주를 V1 정렬 E(scripts/v2/phase1_lib.align_lex, phase1_run.analyze_utt 가 쓰는 정렬, 커밋 07f143f)로 읽는다.
  - 설정(phase3.md §12): 언어 ko, transcribe, 타임스탬프 없음, 이전 문맥 없음, greedy. 백엔드 cpu(fp32, 배치 1). 모델 리비전 = models.json.
사전 문서에 없어 여기서 정한 것(실행 전 커밋, prereg_deviations.md «편차 5»)
  디코딩: transformers WhisperForConditionalGeneration.generate(input_features, language="ko", task="transcribe",
          return_timestamps=False, num_beams=1, do_sample=False, max_new_tokens=ntok(W)+40). 그 밖의 생성 설정
          (suppress_tokens 등)은 각 리비전의 generation_config 기본값. 생성된 접두가 models.json prefix_ids 와 같은지 확인한다.
  읽기: hyp 를 phase1_lib.normalize(W 와 같은 함수)로 정규화 → align_lex(W, hyp) 에서 i = 목표 char_idx 인 연산을 찾는다.
        free_cat =
          empty_output   : 정규화 hyp 가 빈 문자열
          target_deleted : 그 i 의 연산이 del
          lenis|aspirated|fortis : eq 또는 sub 로 맞선 hyp 음절의 초성이 목표와 같은 계열(phase1_lib.onset_cat 계열 같음)
          other_onset    : 맞선 hyp 글자가 다른 계열의 초성·초성 없음·한글 아님
        same_word: 목표 음절을 포함한 어절이 hyp 에 그대로(정답판 W 또는 대안판 W′ 의 어절과 같은 문자열) 있는지(기술용).
  요약(analyze, 기술 — 판정어 없음):
    ① free_cat 비율: 모델별 전체, VOT 단계 × F0 단계별(«기타» 비율을 먼저 본다).
    ② 조건부 일치율 agree_given_free_in_lenis_aspirated = free_cat ∈ {lenis, aspirated} 인 자극 중,
       자유 디코딩 범주 = 강제 디코딩 선택(L > 0 이면 aspirated) 인 비율. 분모를 키에 같이 적는다.
    ③ 자유 디코딩 단서 비중 w_F0_free: free_cat ∈ {lenis, aspirated} 자극에서 y = 1[aspirated] 를
       항목 조건부 로지스틱(statsmodels ConditionalLogit, groups = item; 응답이 한쪽뿐인 항목은 정보 없음으로 빠진다)
       y ~ VOT_n + F0_n 으로 적합(VOT_n = 측정 VOT/22.8, F0_n = 측정 F0 이동/1.846 — phase3_stats.py 와 같은 척도).
       w_F0_free = |β_F0| / (|β_VOT| + |β_F0|). CI = 항목 군집 부트스트랩 B = 2,000, 시드 20261126, 백분위 95%,
       적합 실패는 세고 뺀다. 강제 디코딩 w_F0(cue_weights.json)와 나란히 둔다(검정 없음).
    ④ 경계 비교: (VOT 단계, F0 단계) 칸마다 자유 디코딩 P(aspirated | lenis·aspirated 출력)와 강제 디코딩 평균 σ(L).
       칸 35개의 두 값을 나란히 두고 피어슨 r 을 낸다(기술).
출력
  confirm : results/v2/phase3/free_decode_<model>.csv (stim_id, item_id, split, stratum, category, free_cat, op,
            hyp_onset_series, same_word, n_gen_tokens, hit_max) — 전사 원문 없음
            원문 캐시: data/cache/v2_phase3_free/<model>_<split>.jsonl (git 밖)
  develop 연기 시험: results/v2/phase3/free_decode_smoke/free_decode_<model>_develop.csv
  analyze : results/v2/stats/rq3_free_decode.json (v7_stats.save_json, prespecified_secondary)
usage:
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_free_decode.py decode --split confirm --models whisper-small,whisper-large-v3,whisper-large-v3-turbo
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_free_decode.py decode --split develop --models whisper-small --limit 20
  <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_free_decode.py analyze
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
P3 = os.path.join(ROOT, "results", "v2", "phase3")
CACHE = os.path.join(ROOT, "data", "cache", "v2_phase3_free")
MODELS = ["whisper-small", "whisper-large-v3", "whisper-large-v3-turbo"]
COLS = ["stim_id", "item_id", "split", "stratum", "category", "free_cat", "op", "hyp_onset_series", "same_word",
        "n_gen_tokens", "hit_max"]


def read_target(W, hyp_n, k, P1L):
    if hyp_n == "":
        return "empty_output", "", ""
    ops = P1L.align_lex(W, hyp_n)
    tgt = [(op, i, j) for op, i, j in ops if op != "ins" and i == k]
    if not tgt:
        return "target_deleted", "missing", ""
    op, i, j = tgt[0]
    if op == "del":
        return "target_deleted", op, ""
    hc = hyp_n[j]
    r, h = P1L.onset_cat(W[k]), P1L.onset_cat(hc)
    if h is None:
        return "other_onset", op, ""
    if r is not None and h[0] == r[0]:
        return h[1], op, h[0]
    return "other_onset", op, h[0]


def word_of(text, k):
    s = text.rfind(" ", 0, k) + 1
    e = text.find(" ", k)
    return text[s:] if e < 0 else text[s:e]


def cmd_decode(a):
    import soundfile as sf
    import phase1_lib as P1L
    import phase3_score as PS
    models = {m["name"]: m for m in json.load(open(os.path.join(P3, "models.json"), encoding="utf-8"))["models"]}
    man = [r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))
           if r["split"] == a.split and r["excluded"] == "0"]
    if a.limit:
        man = man[:a.limit]
    ref, ci, norm = PS.load_texts()
    os.makedirs(CACHE, exist_ok=True)
    for name in a.models.split(","):
        if a.split == "confirm":
            out = os.path.join(P3, f"free_decode_{name}.csv")
            if os.path.exists(out):
                sys.exit(f"{os.path.relpath(out, ROOT)} 이미 있음 — confirm 자유 디코딩은 모델마다 한 번")
        else:
            d = os.path.join(P3, "free_decode_smoke")
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, f"free_decode_{name}_develop.csv")
            if os.path.exists(out):
                sys.exit(f"{os.path.relpath(out, ROOT)} 이미 있음")
        sc = PS.Scorer(models[name], "cpu")
        torch = sc.torch
        # generate 는 접두를 빼고 새 토큰만 돌려준다 → 프로세서가 만드는 디코더 프롬프트로 접두를 확인한다
        dp = [t for _pos, t in sc.proc.get_decoder_prompt_ids(language="ko", task="transcribe", no_timestamps=True)]
        assert [sc.prefix[0]] + dp == sc.prefix, f"디코더 프롬프트 {dp} ≠ models.json prefix_ids {sc.prefix}"
        t0 = time.time()
        rows, cache_rows = [], []
        for n_done, r in enumerate(man):
            utt, k = ci[r["item_id"]]
            W = norm(ref[utt])
            _w2, cat0 = PS.swap_onset(W, k)
            assert cat0 == r["category"]
            x, sr = sf.read(os.path.join(ROOT, r["wav"]), dtype="float32")
            f = sc.proc.feature_extractor(x, sampling_rate=16000, return_tensors="pt").input_features
            ntok = len(sc.tok.encode(" " + W, add_special_tokens=False))
            mx = ntok + 40
            with torch.no_grad():
                g = sc.m.generate(input_features=f, language="ko", task="transcribe", return_timestamps=False,
                                  num_beams=1, do_sample=False, max_new_tokens=mx)
            seq = g[0].tolist()
            assert not any(t > sc.eot and t not in sc.prefix for t in seq), f"특수·타임스탬프 토큰이 출력에 있다: {seq[:8]}"
            body = [t for t in seq if t < sc.eot]
            hyp = sc.tok.decode(body, skip_special_tokens=True)
            hyp_n = norm(hyp)
            fc, op, ser = read_target(W, hyp_n, k, P1L)
            w_ref = word_of(W, k)
            w_alt = word_of(_w2, k)
            hw = set(hyp_n.split(" "))
            rows.append(dict(stim_id=r["stim_id"], item_id=r["item_id"], split=r["split"], stratum=r["stratum"],
                             category=r["category"], free_cat=fc, op=op, hyp_onset_series=ser,
                             same_word=("W" if w_ref in hw else ("Wprime" if w_alt in hw else "")),
                             n_gen_tokens=len(body), hit_max=int(len(body) >= mx)))
            cache_rows.append({"stim_id": r["stim_id"], "hyp": hyp, "hyp_n": hyp_n, "tokens": seq})
            if (n_done + 1) % 250 == 0:
                print(f"{name} {n_done + 1}/{len(man)} {time.time() - t0:.0f}s", flush=True)
        with open(out, "w", newline="", encoding="utf-8") as fo:
            wr = csv.DictWriter(fo, fieldnames=COLS)
            wr.writeheader()
            wr.writerows(rows)
        with open(os.path.join(CACHE, f"{name}_{a.split}.jsonl"), "w", encoding="utf-8") as fo:
            for c in cache_rows:
                fo.write(json.dumps(c, ensure_ascii=False) + "\n")
        log = dict(command=" ".join([".venv/bin/python", "scripts/v2/phase3_free_decode.py"] + sys.argv[1:]),
                   git_commit=PS.git_head(), model=name, revision=models[name]["revision"], split=a.split,
                   n_stimuli=len(rows), seconds=round(time.time() - t0, 1),
                   seconds_per_stimulus=round((time.time() - t0) / max(1, len(rows)), 4),
                   out=os.path.relpath(out, ROOT), started=time.strftime("%F %T", time.localtime(t0)))
        with open(os.path.join(P3, "free_decode_runs.jsonl"), "a", encoding="utf-8") as fo:
            fo.write(json.dumps(log, ensure_ascii=False) + "\n")
        print(json.dumps({k: log[k] for k in ("model", "split", "n_stimuli", "seconds", "seconds_per_stimulus")}), flush=True)


def cmd_analyze(a):
    import math
    import numpy as np
    import v7_stats as S
    from statsmodels.discrete.conditional_models import ConditionalLogit
    man = {r["stim_id"]: r for r in csv.DictReader(open(os.path.join(P3, "stimuli_manifest.csv"), encoding="utf-8"))}
    cw = json.load(open(os.path.join(P3, "cue_weights.json"), encoding="utf-8"))
    body = {"definition": "scripts/v2/phase3_free_decode.py 머리말(실행 전 커밋), prereg_deviations 편차 5", "models": {}}
    inputs = []
    for name in MODELS:
        fp = os.path.join(P3, f"free_decode_{name}.csv")
        sp = os.path.join(P3, f"scores_{name}.csv")
        inputs += [fp, sp]
        fr = list(csv.DictReader(open(fp, encoding="utf-8")))
        Ls = {r["stim_id"]: float(r["L"]) for r in csv.DictReader(open(sp, encoding="utf-8")) if r["split"] == "confirm"}
        cats = ["lenis", "aspirated", "fortis", "other_onset", "target_deleted", "empty_output"]
        tot = {c: sum(r["free_cat"] == c for r in fr) for c in cats}
        cells = {}
        for r in fr:
            m = man[r["stim_id"]]
            key = (m["target_vot_ms"], m["target_f0_st"])
            c = cells.setdefault(key, {"n": 0, **{x: 0 for x in cats}, "sigL": []})
            c["n"] += 1
            c[r["free_cat"]] += 1
            c["sigL"].append(1 / (1 + math.exp(-Ls[r["stim_id"]])))
        la = [r for r in fr if r["free_cat"] in ("lenis", "aspirated")]
        agree = sum((r["free_cat"] == "aspirated") == (Ls[r["stim_id"]] > 0) for r in la)
        # ③ 조건부 로지스틱
        y = np.array([r["free_cat"] == "aspirated" for r in la], float)
        X = np.array([[float(man[r["stim_id"]]["measured_vot_ms"]) / 22.8, float(man[r["stim_id"]]["measured_f0_st"]) / 1.846] for r in la])
        g = np.array([r["item_id"] for r in la])

        def fitw(yy, XX, gg):
            try:
                res = ConditionalLogit(yy, XX, groups=gg).fit(disp=0, method="bfgs", maxiter=200)
                b = res.params
                if not np.all(np.isfinite(b)):
                    return None
                return float(abs(b[1]) / (abs(b[0]) + abs(b[1]))), [float(b[0]), float(b[1])]
            except Exception:  # noqa: BLE001
                return None
        pt = fitw(y, X, g)
        items = sorted(set(g))
        idx = {it: np.nonzero(g == it)[0] for it in items}
        rng = np.random.default_rng(20261126)
        ws, fails = [], 0
        for _ in range(2000):
            pick = rng.integers(0, len(items), len(items))
            sel = np.concatenate([idx[items[p]] for p in pick])
            gg = np.concatenate([np.full(len(idx[items[p]]), "%s#%d" % (items[p], q)) for q, p in enumerate(pick)])
            rr = fitw(y[sel], X[sel], gg)
            if rr is None:
                fails += 1
            else:
                ws.append(rr[0])
        ci = [float(np.percentile(ws, 2.5)), float(np.percentile(ws, 97.5))] if ws else [None, None]
        cl = []
        for key in sorted(cells, key=lambda k: (float(k[1]), float(k[0]))):
            c = cells[key]
            nla = c["lenis"] + c["aspirated"]
            cl.append({"vot_ms": float(key[0]), "f0_st": float(key[1]), "n": c["n"],
                       "other_rate": (c["n"] - nla) / c["n"],
                       "p_asp_free_given_lenis_aspirated": (c["aspirated"] / nla) if nla else None,
                       "n_lenis_aspirated": nla, "mean_sigmoid_L_forced": float(np.mean(c["sigL"])),
                       **{"n_" + x: c[x] for x in cats}})
        pairs = [(c["p_asp_free_given_lenis_aspirated"], c["mean_sigmoid_L_forced"]) for c in cl
                 if c["p_asp_free_given_lenis_aspirated"] is not None]
        r_cells = float(np.corrcoef(*zip(*pairs))[0, 1]) if len(pairs) > 2 else None
        fm = [m for m in cw["models"] if m["name"] == name][0]
        fw = {k: fm[k] for k in ("stage", "w_f0", "w_f0_ci", "vot_coef", "f0_coef")}
        body["models"][name] = {
            "n_stimuli": len(fr), "free_cat_counts": tot, "free_cat_rates": {c: tot[c] / len(fr) for c in cats},
            "agree_given_free_in_lenis_aspirated": {"rate": agree / len(la) if la else None, "numerator": agree,
                                                    "denominator_free_in_lenis_aspirated": len(la)},
            "w_F0_free_conditional_logit": {"point": pt[0] if pt else None, "beta_vot_f0": pt[1] if pt else None,
                                            "ci95_item_bootstrap": ci, "n_boot_ok": len(ws), "n_boot_fail": fails,
                                            "n_items": len(items)},
            "w_F0_forced_cue_weights_json": fw,
            "cells_vot_by_f0": cl, "pearson_r_cells_free_vs_forced": r_cells,
            "hit_max_tokens": sum(int(r["hit_max"]) for r in fr)}
    S.save_json("rq3_free_decode", body, "prespecified_secondary", inputs=inputs)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("decode")
    d.add_argument("--split", required=True, choices=["develop", "confirm"])
    d.add_argument("--models", default=",".join(MODELS))
    d.add_argument("--limit", type=int, default=0)
    sp.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "decode":
        if a.split == "develop" and not a.limit:
            sys.exit("develop 은 연기 시험(--limit)만")
        if a.split == "confirm" and a.limit:
            sys.exit("confirm 은 전량 한 번")
        cmd_decode(a)
    else:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
