#!/usr/bin/env python3
"""RQ4 중첩 학습 부분집합 1h ⊂ 10h ⊂ full (turn 119, prereg/v2_phase4.md §2 규칙 그대로).

규칙(§2 원문):
  - 화자 82명을 정렬한 뒤 random.Random("20261126:rq4_subsets").shuffle 한다.
  - 그 순서대로 화자를 통째로 넣으며 누적 시간이 1.0 h 이상이 되면 1h, 10.0 h 이상이 되면 10h 로 한다. full 은 전부다.
구현 선택(문서가 정하지 않은 것, 여기서 고정):
  - «정렬»은 화자 ID 의 정수 정렬(Zeroth 화자 ID 는 정수, 문자열 정렬과 같은지 출력에 기록).
  - 시간은 zeroth_inventory.json 과 같은 방식(soundfile.info 헤더 frames/samplerate, 디코드 없음).
  - 화자 = 발화 ID 의 첫 마디(parquet speaker_id 와 일치하는지 검사).
입력: results/v2/overlap/train_pool_ids.txt (sha256 faf582e2…, §2) · data/raw/kresnik__zeroth_korean/data/train-*.parquet
출력: results/v2/phase5_pilot/subsets.json · results/v2/phase5_pilot/subset_{1h,10h,full}_ids.txt
실행: .venv/bin/python scripts/v2/rq4_subsets.py   (오디오는 읽지만 정답 텍스트는 읽지 않는다)
"""
import glob, hashlib, io, json, os, random, subprocess, sys

import pyarrow.parquet as pq
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POOL = os.path.join(ROOT, "results", "v2", "overlap", "train_pool_ids.txt")
POOL_SHA = "faf582e2e77ff3eb8b026a9a98d1834772d98a56cee944c1d453942550ef694a"
SEED = "20261126:rq4_subsets"
OUT = os.path.join(ROOT, "results", "v2", "phase5_pilot")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/rq4_subsets.py"],
                       capture_output=True, text=True).stdout.strip()
    return r + ("-dirty" if d else "")


def main():
    assert sha(POOL) == POOL_SHA, "train_pool_ids.txt sha256 불일치"
    pool = sorted(l.strip() for l in open(POOL) if l.strip())
    want = set(pool)
    dur, spk_col = {}, {}
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        pfile = pq.ParquetFile(pf)
        for b in pfile.iter_batches(batch_size=512, columns=["id", "speaker_id", "audio"]):
            for r in b.to_pylist():
                if r["id"] not in want:
                    continue
                inf = sf.info(io.BytesIO(r["audio"]["bytes"]))
                dur[r["id"]] = inf.frames / inf.samplerate
                spk_col[r["id"]] = str(r["speaker_id"])
    missing = sorted(want - set(dur))
    assert not missing, f"오디오 없음 {len(missing)}"
    spk_of = {i: i.split("_")[0] for i in pool}
    mism = [i for i in pool if spk_of[i] != spk_col[i]]
    assert not mism, f"화자 ID 불일치 {mism[:5]}"
    speakers = sorted(set(spk_of.values()), key=int)
    str_sorted_same = speakers == sorted(set(spk_of.values()))
    order = list(speakers)
    random.Random(SEED).shuffle(order)
    spk_h = {s: sum(dur[i] for i in pool if spk_of[i] == s) / 3600 for s in speakers}
    cut, acc = {}, 0.0
    for k, s in enumerate(order):
        acc += spk_h[s]
        if "1h" not in cut and acc >= 1.0:
            cut["1h"] = k + 1
        if "10h" not in cut and acc >= 10.0:
            cut["10h"] = k + 1
    cut["full"] = len(order)
    os.makedirs(OUT, exist_ok=True)
    res = dict(rule="prereg/v2_phase4.md §2: 화자 정수 정렬 → random.Random('20261126:rq4_subsets').shuffle → 화자 통째 누적, ≥1.0h·≥10.0h 에서 자름",
               seed=SEED, pool=os.path.relpath(POOL, ROOT), pool_sha256=POOL_SHA, n_pool_utts=len(pool),
               n_pool_speakers=len(speakers), speaker_sort="int", speaker_sort_int_equals_str=str_sorted_same,
               duration_method="soundfile.info(BytesIO(audio.bytes)) frames/samplerate (zeroth_inventory.json 과 같음)",
               speaker_order=order, speaker_hours={s: round(spk_h[s], 4) for s in order}, subsets={},
               command=".venv/bin/python scripts/v2/rq4_subsets.py", git_commit=git_commit())
    prev = set()
    for name in ("1h", "10h", "full"):
        spk = order[: cut[name]]
        ids = sorted(i for i in pool if spk_of[i] in set(spk))
        assert prev <= set(ids)
        prev = set(ids)
        p = os.path.join(OUT, f"subset_{name}_ids.txt")
        with open(p, "w") as f:
            f.write("\n".join(ids) + "\n")
        secs = [dur[i] for i in ids]
        res["subsets"][name] = dict(ids_file=os.path.relpath(p, ROOT), sha256=sha(p), n_utts=len(ids), n_speakers=len(spk),
                                    speakers=sorted(spk, key=int), hours=round(sum(secs) / 3600, 4),
                                    mean_sec=round(sum(secs) / len(secs), 3), max_sec=round(max(secs), 3),
                                    n_over_30s=sum(1 for x in secs if x > 30.0))
    res["nested_ok"] = True
    json.dump(res, open(os.path.join(OUT, "subsets.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("n_utts", "n_speakers", "hours", "max_sec", "n_over_30s", "sha256")}
                      for k, v in res["subsets"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
