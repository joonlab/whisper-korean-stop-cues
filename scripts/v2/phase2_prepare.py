#!/usr/bin/env python3
"""V2 본 측정 준비 (turn 106, D-V2-2).

1. train 표본: 겹침 제거 train 풀(results/v2/overlap/train_pool_ids.txt, 82화자)에서 화자마다 min(12, 보유) 발화를
   random.Random(SEED).sample 로 고른다(화자 ID 정렬 순, 화자 안 ID 정렬 뒤 추출). → results/v2/phase2/train_sample_ids.txt
2. 오디오·정답 꺼내기: HF parquet(kresnik/zeroth_korean) 에서 그 발화만 16 kHz mono PCM16 wav 로
   data/cache/v2_phase2/train_wav/<zeroth_ID>.wav, 정답은 data/cache/v2_phase2/train_ref.jsonl (git 제외).
3. 성별: AUDIO_INFO 의 0열(SPEAKERID)·2열(SEX)만 읽는다.
결과 파일에는 ID·화자·성별·길이만 쓴다(전사 원문 없음).
usage: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_prepare.py
"""
import glob
import io
import json
import os
import random
import subprocess
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEED = 20261126
PER_SPK = 12
CACHE = os.path.join(ROOT, "data", "cache", "v2_phase2")
OUT = os.path.join(ROOT, "results", "v2", "phase2")


def sex_map():
    m = {}
    for i, line in enumerate(open(os.path.join(ROOT, "data", "raw", "openslr_slr40", "AUDIO_INFO"), encoding="utf-8")):
        f = line.rstrip("\n").split("|")
        if i and len(f) >= 3:
            m[f[0]] = f[2]
    return m


def main():
    os.makedirs(os.path.join(CACHE, "train_wav"), exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pool = sorted(l.strip() for l in open(os.path.join(ROOT, "results", "v2", "overlap", "train_pool_ids.txt")) if l.strip())
    by = defaultdict(list)
    for i in pool:
        by[i.split("_")[0]].append(i)
    rng = random.Random(SEED)
    pick = []
    for spk in sorted(by, key=int):
        ids = sorted(by[spk])
        pick += sorted(rng.sample(ids, min(PER_SPK, len(ids))))
    want = set(pick)
    sexes = sex_map()
    refs, info = {}, {}
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        t = pq.read_table(pf, columns=["id", "speaker_id", "audio", "text"])
        for r in t.to_pylist():
            if r["id"] not in want:
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float64")
            if x.ndim > 1:
                x = x.mean(axis=1)
            assert sr == 16000, (r["id"], sr)
            zid = "zeroth_" + r["id"]
            sf.write(os.path.join(CACHE, "train_wav", zid + ".wav"), np.clip(x, -1, 1), sr, subtype="PCM_16")
            refs[zid] = r["text"]
            info[zid] = dict(speaker="zeroth:" + str(r["speaker_id"]), dur=round(len(x) / sr, 3))
    missing = [i for i in pick if "zeroth_" + i not in info]
    with open(os.path.join(CACHE, "train_ref.jsonl"), "w", encoding="utf-8") as f:
        for zid in sorted(refs):
            f.write(json.dumps(dict(id=zid, ref=refs[zid], audio=os.path.relpath(os.path.join(CACHE, "train_wav", zid + ".wav"), ROOT),
                                    speaker=info[zid]["speaker"]), ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "train_sample_ids.txt"), "w") as f:
        f.write("\n".join("zeroth_" + i for i in pick) + "\n")
    spk_n = defaultdict(int)
    for i in pick:
        spk_n[i.split("_")[0]] += 1
    meta = dict(command=".venv/bin/python scripts/v2/phase2_prepare.py", seed=SEED, per_speaker=PER_SPK,
                git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                n_utts=len(pick), n_speakers=len(spk_n), n_missing_audio=len(missing),
                speakers_below_12={k: v for k, v in spk_n.items() if v < PER_SPK},
                sex_counts={s: sum(1 for k in spk_n if sexes.get(k) == s) for s in ("f", "m")},
                hours=round(sum(v["dur"] for v in info.values()) / 3600, 3))
    json.dump(meta, open(os.path.join(OUT, "train_sample_meta.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
