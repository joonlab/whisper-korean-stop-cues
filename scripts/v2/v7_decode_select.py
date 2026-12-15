#!/usr/bin/env python3
"""V7 (g) dev 요약과 D2 선택 — reports/phase5_plan.md 3.2 절(D-V7-3)·부록 A.4·A.5 (계획 커밋 85e2e45).

입력: results/v2/decode_baseline/dev/<profile>/<layer>/hyp.jsonl (D1, D2 격자 4점) + 옛 B_t0 dev 행(stt/<e>/<n>/hyp.jsonl, 읽기만).
지표(발화 = (층, id), 4층 합산):
  CER         : src/eval/metrics.per_utt(normalize(ref), normalize(hyp)) 의 공백 포함 문자 편집 / max(len,1) 합 비율(M3).
                실패 행(status ≠ ok)은 hyp="" 로 센다(정답 글자 전부 삭제).
  TH-tail     : 공백 지운 정규화 h·r 에서 꼬리 초과 길이 L(부록 A.4), L ≥ 4 인 발화 수와 L 합.
  TH-phrase   : h 가 상투구로 끝나고 r 은 그렇지 않은 발화 수.
  AM-1        : 첫 창이 아닌 segment 중 no_speech_prob > 0.6 이 있는 발화 수(설정 의존 참고값).
  empty       : 정규화 hyp 가 빈 발화 수. failed: status ≠ ok. RTF = Σ wall_s / Σ audio_sec.
  CI          : 단위 = Zeroth 화자, FLEURS sent_group(4층 동시 재표본), 부트스트랩 B=10,000 PCG64(0)(v7_stats 공통부).
선택(D-V7-3): D2 후보 중 4층 합산 CER 최소. 최소와의 차가 0.05 pp 미만인 후보가 여럿이면 TH-tail 발화 수(4층 합) 최소,
             그다음 공격성 낮은 것, 그다음 여백 큰 것.
출력: results/v2/decode_baseline/dev/selection.json (--baseline-only 면 아무것도 쓰지 않고 B_t0 재현 대조만 출력).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/v2"))
from textnorm import normalize  # noqa: E402
from eval.metrics import per_utt  # noqa: E402
import v7_stats as S  # noqa: E402

LAYERS = ["wl3_clean", "wl3_noisy", "wl3t_clean", "wl3t_noisy"]
D2 = [(1, 150), (1, 400), (3, 150), (3, 400)]
PROFILES = ["B_t0", "D1"] + ["D2_a%d_p%d" % g for g in D2]
PHRASES = ["시청해주셔서감사합니다", "다음영상에서만나요", "구독과좋아요", "감사합니다"]
TIE_PP = 0.05
DEV = ROOT / "results/v2/decode_baseline/dev"


def tail_excess(h, r):
    """L = |h| − i*, i* = 최소 i 로 d(i) + (|h| − i) = ed(h, r). d(i) = ed(h[:i], r). 행 단위 벡터화 DP."""
    m = len(r)
    if not h:
        return 0
    rv = np.frombuffer(r.encode("utf-32-le"), dtype=np.uint32) if m else np.zeros(0, np.uint32)
    ar = np.arange(m + 1)
    row = ar.astype(np.int64)                       # d(0) 행: ed("", r[:j]) = j
    dcol = [int(row[m])]
    for ch in h:
        c = np.uint32(ord(ch))
        tmp = np.empty(m + 1, np.int64)
        tmp[0] = row[0] + 1
        if m:
            tmp[1:] = np.minimum(row[1:] + 1, row[:-1] + (rv != c))
        row = np.minimum.accumulate(tmp - ar) + ar   # 같은 행 안 삽입(왼쪽에서 +1) 전파
        dcol.append(int(row[m]))
    H, ed = len(h), dcol[-1]
    for i in range(H + 1):
        if dcol[i] + (H - i) == ed:
            return H - i
    return 0


def am1(segs):
    if not segs:
        return False
    m = min(s["seek"] for s in segs)
    return any(s["seek"] != m and (s["no_speech_prob"] or 0) > 0.6 for s in segs)


def load_manifest():
    man = {}
    for l in open(ROOT / "data/manifest.jsonl", encoding="utf-8"):
        x = json.loads(l)
        man[x["id"]] = x
    return man


def rows_for(profile, layer, ids):
    if profile == "B_t0":
        e, n = layer.split("_")
        p = ROOT / "stt" / e / n / "hyp.jsonl"
    else:
        p = DEV / profile / layer / "hyp.jsonl"
    rr = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            x = json.loads(l)
            rr[x["id"]] = x
    missing = [i for i in ids if i not in rr]
    if missing:
        raise SystemExit("%s/%s: dev 행 %d개 없음" % (profile, layer, len(missing)))
    return [rr[i] for i in ids], p


def summarize(profile, man, ids):
    units, E, N, per_layer, files = [], [], [], {}, []
    for L in LAYERS:
        rows, p = rows_for(profile, L, ids)
        files.append(p)
        e_l, n_l = [], []
        c = {"th_tail_utts": 0, "th_tail_chars": 0, "th_phrase_utts": 0, "am1_utts": 0, "empty": 0, "failed": 0,
             "vad_trimmed": 0, "vad_untrimmed_reason": {}, "wall_s": 0.0, "audio_sec": 0.0, "n": len(rows)}
        for i, r in zip(ids, rows):
            ok = r.get("status") == "ok"
            hyp = r.get("hyp", "") if ok else ""
            rn, hn = normalize(man[i]["ref"]), normalize(hyp)
            pu = per_utt(rn, hn)
            e_l.append(pu[0]); n_l.append(pu[1])
            u = man[i]["speaker"] if man[i]["dataset"] == "zeroth" else man[i]["sent_group"]
            units.append(str(u))
            hs, rs = hn.replace(" ", ""), rn.replace(" ", "")
            Lx = tail_excess(hs, rs)
            c["th_tail_utts"] += Lx >= 4
            c["th_tail_chars"] += Lx
            c["th_phrase_utts"] += any(hs.endswith(ph) and not rs.endswith(ph) for ph in PHRASES)
            c["am1_utts"] += am1(r.get("segments") or [])
            c["empty"] += hn == ""
            c["failed"] += not ok
            if r.get("vad_trimmed"):
                c["vad_trimmed"] += 1
            elif r.get("vad_reason"):
                c["vad_untrimmed_reason"][r["vad_reason"]] = c["vad_untrimmed_reason"].get(r["vad_reason"], 0) + 1
            c["wall_s"] += r.get("wall_s") or 0.0
            c["audio_sec"] += r.get("audio_sec") or 0.0
        e_l, n_l = np.array(e_l, float), np.array(n_l, float)
        c["cer"] = float(e_l.sum() / n_l.sum())
        c["rtf"] = c["wall_s"] / c["audio_sec"] if c["audio_sec"] else None
        for ds in ("fleurs", "zeroth"):
            m = np.array([man[i]["dataset"] == ds for i in ids])
            c["cer_" + ds] = float(e_l[m].sum() / n_l[m].sum())
        per_layer[L] = c
        E.append(e_l); N.append(n_l)
    return {"per_layer": per_layer, "E": np.concatenate(E), "N": np.concatenate(N), "units": units, "files": files}


def main():
    man = load_manifest()
    ids = [i for i, x in man.items() if x["split"] == "dev"]
    ids.sort()
    base_only = "--baseline-only" in sys.argv
    profs = ["B_t0"] if base_only else PROFILES
    res = {p: summarize(p, man, ids) for p in profs}
    # 재현 대조: 옛 dev C0 지표(results/e2/dev_c0_metrics.json)
    old = json.loads((ROOT / "results/e2/dev_c0_metrics.json").read_text(encoding="utf-8"))
    checks = []
    for L in LAYERS:
        for ds in ("fleurs", "zeroth"):
            o = old["cells"][L]["by_dataset"][ds]["cer"]
            nv = res["B_t0"]["per_layer"][L]["cer_" + ds]
            checks.append({"key": "%s.%s.cer" % (L, ds), "new": nv, "old": o, "ok": abs(round(nv, 6) - o) <= 1e-6})
        o = old["cells"][L]["c0prime_affected_utts"]
        nv = res["B_t0"]["per_layer"][L]["am1_utts"]
        checks.append({"key": "%s.c0prime_affected_utts" % L, "new": nv, "old": o, "ok": nv == o})
    bad = [c for c in checks if not c["ok"]]
    print("B_t0 dev 재현 대조 %d건 · 실패 %d" % (len(checks), len(bad)))
    for c in bad:
        print("  FAIL", c)
    if bad:
        sys.exit(1)
    if base_only:
        print(json.dumps({L: {k: v for k, v in res["B_t0"]["per_layer"][L].items() if k != "vad_untrimmed_reason"}
                          for L in LAYERS}, ensure_ascii=False, indent=0)[:2500])
        return
    units = res["B_t0"]["units"]
    out = {"split": "dev", "n_utts_per_layer": len(ids), "n_items": len(units),
           "n_clusters": len(set(units)),
           "cluster_def": "Zeroth = speaker, FLEURS = sent_group, 4층 동시 재표본",
           "rule": "D-V7-3: D2 후보 중 4층 합산 CER 최소; 최소와 차 < 0.05 pp 이면 TH-tail 발화 수 최소 → 공격성 낮은 것 → 여백 큰 것",
           "profiles": {}, "reproduction_B_t0": {"n_checks": len(checks), "n_fail": 0, "checks": checks}}
    for p, s in res.items():
        cer = float(s["E"].sum() / s["N"].sum())
        entry = {"cer_pooled": cer, "per_layer": s["per_layer"],
                 "totals": {k: sum(s["per_layer"][L][k] for L in LAYERS)
                            for k in ("th_tail_utts", "th_tail_chars", "th_phrase_utts", "am1_utts", "empty", "failed", "vad_trimmed")}}
        if p != "B_t0":
            assert s["units"] == units
            r = S.ratio_test(units, s["E"] - res["B_t0"]["E"], s["N"])
            r.pop("_DNS"); r.pop("p", None)
            entry["minus_B_t0"] = {"delta_cer": r["delta"], "ci95": r["ci95"], "n_units": r["n_units"]}
        out["profiles"][p] = entry
    cand = []
    for a, pad in D2:
        p = "D2_a%d_p%d" % (a, pad)
        cand.append({"profile": p, "aggr": a, "pad": pad, "cer": out["profiles"][p]["cer_pooled"],
                     "th_tail": out["profiles"][p]["totals"]["th_tail_utts"]})
    best = min(c["cer"] for c in cand)
    tied = [c for c in cand if (c["cer"] - best) * 100 < TIE_PP]
    tied.sort(key=lambda c: (c["th_tail"], c["aggr"], -c["pad"]))
    out["selection"] = {"candidates": cand, "min_cer": best, "tied_within_0.05pp": [c["profile"] for c in tied],
                        "chosen_D2": tied[0]["profile"], "D1": "D1",
                        "test_profiles": ["D1", tied[0]["profile"]]}
    inputs = [f for s in res.values() for f in s["files"]] + [ROOT / "data/manifest.jsonl"]
    body = dict(out)
    S.OUTDIR = DEV                                   # selection.json 은 dev 폴더에 둔다
    p = S.save_json("selection", body, "post_hoc", inputs=inputs, defined_after_test_seen=True)
    print("선택:", tied[0]["profile"], "| 후보", [(c["profile"], round(c["cer"] * 100, 3), c["th_tail"]) for c in cand])


if __name__ == "__main__":
    main()
