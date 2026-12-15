#!/usr/bin/env python3
"""V4 ③ (turn 114): 몰림 규칙 — prereg/v2_phase3.md §3. 자극 후보를 고른 뒤, 채점 전에 한 번만.

사전등록 문장
  조건: 층마다 develop 쪽 후보 토큰 수 < 그 층 후보 토큰의 10%, 또는 develop 쪽 lenis·aspirated 중 하나라도 < 10토큰.
  처리: 파일의 ranked 순서에서 confirm 단위를 develop 으로 하나씩 옮긴다. 조건이 풀리면 멈추고,
        조건이 안 풀려도 develop 쪽 후보 토큰 비율이 30% 이상이 되면 더 옮기지 않는다. develop → confirm 은 없다.
구현
  «후보» = results/v2/phase3/candidates.csv 의 candidate=1 (토큰 조건 1~7). 품질 기준(SNR·재합성)은 넣지 않는다(D-V4-1).
  «ranked 순서의 confirm 단위» = ranked 목록을 앞에서부터 읽으며 confirm 인 단위. 후보 0개인 단위도 순서대로 옮긴다
  (문장이 «하나씩 옮긴다»이고 건너뛰기 규칙이 없다. 후보 0 단위는 수를 바꾸지 않으므로 결과 토큰 수에는 영향이 없다).
  매 이동 뒤 조건과 30% 를 다시 본다. 처음부터 조건이 없으면 옮기지 않는다.
한 번만: results/v2/phase3/split_moves.json 이 이미 있거나 scores_*.csv 가 있으면 멈춘다.
출력: results/v2/phase3/split_moves.json · candidates_final_split.csv(후보 토큰의 최종 split)
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_split_moves.py
"""
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P3 = os.path.join(ROOT, "results", "v2", "phase3")
SPLIT = os.path.join(ROOT, "results", "v2", "rq3_split", "speaker_split.json")
SPLIT_SHA = "98bb69ab2a72059d9a5efa3646489cd031a34c1fb40e5f1f6714761b571f543b"
MIN_SHARE, MIN_CAT, MAX_SHARE = 0.10, 10, 0.30


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def tally(cands, dev_units):
    d = [c for c in cands if c["unit"] in dev_units]
    n = len(cands)
    return dict(n_total=n, n_develop=len(d), n_confirm=n - len(d),
                develop_lenis=sum(c["category"] == "lenis" for c in d), develop_aspirated=sum(c["category"] == "aspirated" for c in d),
                confirm_lenis=sum(c["category"] == "lenis" for c in cands if c["unit"] not in dev_units),
                confirm_aspirated=sum(c["category"] == "aspirated" for c in cands if c["unit"] not in dev_units),
                develop_share=round(len(d) / n, 4) if n else None)


def triggered(t):
    why = []
    if t["n_total"] and t["n_develop"] < MIN_SHARE * t["n_total"]:
        why.append("develop 토큰 < 10%")
    if t["develop_lenis"] < MIN_CAT:
        why.append("develop lenis < 10")
    if t["develop_aspirated"] < MIN_CAT:
        why.append("develop aspirated < 10")
    return why


def main():
    # --dry-snr: 파일을 쓰지 않고 «후보 = 조건 1~7 + SNR ≥ 15 dB» 로 읽었을 때의 이동만 출력(D-V4-1 민감도, 적용하지 않음)
    dry = "--dry-snr" in sys.argv[1:]
    out = os.path.join(P3, "split_moves.json")
    if os.path.exists(out) and not dry:
        sys.exit("split_moves.json 이 이미 있다 — 몰림 규칙은 한 번만(prereg §3)")
    if glob.glob(os.path.join(P3, "scores_*.csv")):
        sys.exit("채점 결과가 있다 — 몰림 규칙은 채점 전에만")
    sp = json.load(open(SPLIT, encoding="utf-8"))
    assert sp["sha256_of_strata"] == SPLIT_SHA
    cpath = os.path.join(P3, "candidates.csv")
    cands_all = [r for r in csv.DictReader(open(cpath, encoding="utf-8")) if r["candidate"] == "1"
                 and (not dry or r["snr_pass"] == "1")]
    res = dict(command=".venv/bin/python scripts/v2/phase3_split_moves.py", git_commit=git_head(),
               rule="prereg/v2_phase3.md §3 (조건 10%·각 범주 10토큰, 상한 develop 비율 30%, ranked 순서, confirm→develop 만)",
               candidate_definition="candidates.csv candidate=1 (토큰 조건 1~7, 품질 기준 전 — D-V4-1)",
               inputs_sha256={"results/v2/phase3/candidates.csv": hashlib.sha256(open(cpath, "rb").read()).hexdigest(),
                              "results/v2/rq3_split/speaker_split.json(sha256_of_strata)": SPLIT_SHA},
               strata={})
    final = {}
    for st in ("zeroth_dev", "zeroth_train", "fleurs_dev"):
        S = sp["strata"][st]
        cands = [c for c in cands_all if c["stratum"] == st]
        dev = set(S["develop"])
        before = tally(cands, dev)
        why0 = triggered(before)
        moves, stop = [], None
        queue = [u for u in S["ranked"] if u not in dev]
        t = before
        if not why0:
            stop = "조건 없음 — 옮기지 않음"
        while stop is None:
            if t["develop_share"] is not None and t["develop_share"] >= MAX_SHARE:
                stop = "develop 비율 ≥ 30% — 조건이 남았지만 더 옮기지 않음"
                break
            if not queue:
                stop = "옮길 confirm 단위 없음"
                break
            u = queue.pop(0)
            dev.add(u)
            moved = [c for c in cands if c["unit"] == u]
            t = tally(cands, dev)
            moves.append(dict(order=len(moves) + 1, unit=u, rank_in_ranked=S["ranked"].index(u),
                              tokens_moved=len(moved), lenis_moved=sum(c["category"] == "lenis" for c in moved),
                              aspirated_moved=sum(c["category"] == "aspirated" for c in moved), after=t, still_triggered=triggered(t)))
            if not triggered(t):
                stop = "조건 풀림"
        res["strata"][st] = dict(unit=S["unit"], before=before, triggered_by=why0, moves=moves, after=t, stop_reason=stop,
                                 n_units_develop=len(dev), n_units_confirm=S["n"] - len(dev),
                                 develop_final=sorted(dev), confirm_final=sorted(set(S["ranked"]) - dev))
        for c in cands:
            final[c["token_id"]] = (st, c["unit"], c["category"], "develop" if c["unit"] in dev else "confirm")
    body = json.dumps({k: (v["develop_final"], v["confirm_final"]) for k, v in res["strata"].items()}, ensure_ascii=False, sort_keys=True)
    res["sha256_of_final_units"] = hashlib.sha256(body.encode()).hexdigest()
    if dry:
        for st, v in res["strata"].items():
            print("[dry-snr]", st, "before", v["before"], "moves", [m["unit"] for m in v["moves"]], "after", v["after"], v["stop_reason"])
        return
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(P3, "candidates_final_split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["token_id", "stratum", "unit", "category", "split"])
        for k in sorted(final):
            w.writerow([k, *final[k]])
    for st, v in res["strata"].items():
        print(st, "before", v["before"], "moves", len(v["moves"]), "after", v["after"], v["stop_reason"])


if __name__ == "__main__":
    main()
