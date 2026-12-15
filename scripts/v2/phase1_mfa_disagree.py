"""V1 계획(turn 101): g2pk2 와 MFA 사전의 계열 초성 범주 열 불일치 원인 — dev 정답 전체(426발화). 원문 없이 건수만 출력(예시는 사전 낱말).
재현: .venv/bin/python -W ignore scripts/v2/phase1_mfa_disagree.py <작업폴더>"""
import sys, json, collections
sys.path.insert(0, sys.argv[1] + "/scripts/v2")
import phase1_lib as L
R = sys.argv[1]
man = {json.loads(x)["id"]: json.loads(x) for x in open(R + "/data/manifest.jsonl")}
mfa = L.load_mfa_dict()
c = collections.Counter(); ex = collections.defaultdict(list)
for d in man.values():
    if d["split"] != "dev": continue
    rn = L.normalize(d["ref"]); sr = L.surface_syllables(rn); st = 0
    for k, w in enumerate(rn.split()):
        sw = sr[st:st+len(w)]; st += len(w)
        if w not in mfa or any(x is None for x in sw): continue
        g, m = L.g2p_onset_cats("".join(sw)), L.mfa_onset_cats(mfa[w])
        if g == m: c["agree"] += 1; continue
        # 원인 분류
        if len(g) != len(m): key = "len_diff"
        else:
            diffs = [(a, b, q == 0) for q, (a, b) in enumerate(zip(g, m)) if a != b]
            key = ";".join(f"{'first' if f else 'inner'}:g2p={a}/mfa={b}" for a, b, f in diffs[:2])
        c[key] += 1
        if len(ex[key]) < 2: ex[key].append((w, "".join(sw), " ".join(mfa[w])))
for k, v in c.most_common(14): print(v, k)
