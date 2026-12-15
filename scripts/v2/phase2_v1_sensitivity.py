#!/usr/bin/env python3
"""V1 표면 라벨 민감도 (turn 107 지시 4, D-V2-6). V1 산출물은 고치지 않는다 — 다시 세어 새 파일에만 쓴다.

V1(phase1_run.analyze_utt)과 같은 방식으로 C0 계열 혼동(series_onset·series_onset+coda)의 표면 라벨을 다시 붙인다:
  acoustic     = 정답 음절의 g2pk2 표면 초성 ≠ 가설 음절의 g2pk2 표면 초성
  orthographic = 둘이 같다,  unknown = 어느 한쪽 표면형 없음,  ref_convention = 표기 관행 목록 해당
민감도판: g2pk2 가 «어절 첫 음절의 철자 평음 → 표면 경음»으로 바꾼 경우(어절 경계 경음화)만 표면형을 철자 초성으로 되돌린 뒤
         같은 규칙으로 다시 라벨을 붙인다(정답·가설 양쪽). turn 106 측정에서 이 토큰들이 음향상 평음에 가까웠다(decisions V2-6).
출력: results/v2/phase2/v1_surface_sensitivity.json (원문 없음, 건수만)
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_v1_sensitivity.py
"""
import json
import os
import subprocess
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_lib as L  # noqa: E402
import phase1_run as PR  # noqa: E402

ROOT = L.ROOT
OUT = os.path.join(ROOT, "results", "v2", "phase2", "v1_surface_sensitivity.json")
LAYERS = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]
SER = ("series_onset", "series_onset+coda")


def tensed_boundary(text, smap, i):
    """text[i] 가 어절 첫 음절이고 철자 초성이 평음인데 g2pk2 표면 초성이 경음인가."""
    pos = L.char_positions(text)
    if i is None or i >= len(text) or not pos[i][1] or smap[i] is None:
        return False
    a, b = L.onset_cat(text[i]), L.onset_cat(smap[i])
    return bool(a and b and a[1] == "lenis" and b[1] == "fortis")


def label(rc, hc, a_, b_, conv, w, k):
    if a_ is None or b_ is None:
        s = "unknown"
    else:
        s = "orthographic" if L.decompose(a_)[0] == L.decompose(b_)[0] else "acoustic"
    if conv and PR.is_convention(conv, w, k, hc):
        s = "ref_convention"
    return s


def main():
    man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")}
    conv = PR.load_conventions()
    res = {}
    tot = Counter()
    for split in ("dev", "test"):
        for eng, noise in LAYERS:
            hyp = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(os.path.join(ROOT, "stt", eng, noise, "hyp.jsonl"), encoding="utf-8")}
            c = Counter()
            for uid in sorted(i for i, d in man.items() if d["split"] == split):
                rn, hn = L.normalize(man[uid]["ref"]), L.normalize(hyp[uid])
                ops = L.align_lex(rn, hn)
                sr = sh = None
                words = rn.split(" ")
                pos = L.char_positions(rn)
                for op, i, j in ops:
                    if op != "sub" or rn[i] == " " or hn[j] == " ":
                        continue
                    cl = L.classify_op("sub", rn[i], hn[j])
                    if cl["error_class"] not in SER:
                        continue
                    if sr is None:
                        sr, sh = L.surface_map(rn), L.surface_map(hn)
                    w = words[pos[i][0]]
                    k = i - sum(len(x) + 1 for x in words[:pos[i][0]])
                    orig = label(rn[i], hn[j], sr[i], sh[j], conv, w, k)
                    tr, th = tensed_boundary(rn, sr, i), tensed_boundary(hn, sh, j)
                    a2 = rn[i] if tr else sr[i]
                    b2 = hn[j] if th else sh[j]
                    new = label(rn[i], hn[j], a2, b2, conv, w, k)
                    c["n_series"] += 1
                    c["orig|" + orig] += 1
                    c["rev|" + new] += 1
                    if tr or th:
                        c["n_relies_on_boundary_tensing"] += 1
                        c[f"relies|ref={int(tr)}|hyp={int(th)}"] += 1
                    if orig != new:
                        c[f"changed|{orig}->{new}"] += 1
                    # 표면 범주 기준 계열 혼동(V1 conf:surface)은 acoustic 일 때 정답 표면 범주로 센다
                    if orig == "acoustic":
                        sa = L.onset_cat(sr[i])
                        c["orig_surface_cat|" + (sa[1] if sa else "none")] += 1
                    if new == "acoustic":
                        sa = L.onset_cat(a2)
                        c["rev_surface_cat|" + (sa[1] if sa else "none")] += 1
            res[f"{eng}|{noise}|{split}"] = dict(sorted(c.items()))
            tot.update({f"{split}|{k}": v for k, v in c.items()})
    # 분모: V1 표면 범주 기회(opp:surface) 중 어절 경계 경음화로 경음이 된 어두 기회
    opp = {}
    for split in ("dev", "test"):
        c = Counter()
        for uid in sorted(i for i, d in man.items() if d["split"] == split):
            rn = L.normalize(man[uid]["ref"])
            sr = L.surface_map(rn)
            pos = L.char_positions(rn)
            for i, ch in enumerate(rn):
                if ch == " " or not L.is_hangul(ch) or sr[i] is None:
                    continue
                so = L.onset_cat(sr[i])
                if not so:
                    continue
                p = "initial" if pos[i][1] else "medial"
                c[f"surface|{so[1]}|{p}"] += 1
                if tensed_boundary(rn, sr, i):
                    c["boundary_tensed|initial"] += 1
        opp[split] = dict(sorted(c.items()))
        if c["surface|fortis|initial"]:
            opp[split]["share_of_surface_fortis_initial_from_boundary_tensing"] = round(c["boundary_tensed|initial"] / c["surface|fortis|initial"], 4)
    out = dict(opportunities=opp, command=".venv/bin/python scripts/v2/phase2_v1_sensitivity.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               definition=__doc__.split("\n\n")[1].strip(), by_layer=res, totals=dict(sorted(tot.items())),
               check="n_series 는 V1 확정 계열 혼동 수와 같아야 한다(test clean wl3 21, wl3t 23). V1 파일(results/v2/phase1/*)은 바꾸지 않았다.")
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        print(k, {kk: vv for kk, vv in v.items() if kk.startswith(("n_", "orig|", "rev|", "changed"))})


if __name__ == "__main__":
    main()
