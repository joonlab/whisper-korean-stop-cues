#!/usr/bin/env python3
"""f0 조건의 F0 추출 비용 실측 (turn 122, §7). 학습 풀 전량(13,136발화, 30.50 h)과 dev 426 에 rq4_train.f0_feats 를 그대로 돌린다.
단일 프로세스(학습 중 F0 추출과 같은 조건)로 잰다. CPU 작업이라 heavy 잠금 안에서(MPS 학습과 겹치지 않게).
실행: /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/rq4_f0_cost.py
출력: results/v2/phase5_pilot/f0_cost.json
"""
import glob, io, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main():
    import pyarrow.parquet as pq
    import soundfile as sf
    from rq4_train import f0_feats
    ids = {l.strip() for l in open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "subset_full_ids.txt")) if l.strip()}
    n = 0
    audio = cpu = wall = 0.0
    unvoiced = 0
    t_all = time.time()
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        for b in pq.ParquetFile(pf).iter_batches(batch_size=256, columns=["id", "audio"]):
            for r in b.to_pylist():
                if r["id"] not in ids:
                    continue
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
                w = x.astype("float32") / 32768.0
                c0, t0 = time.process_time(), time.perf_counter()
                f = f0_feats(w)
                cpu += time.process_time() - c0
                wall += time.perf_counter() - t0
                unvoiced += int(f[:, 1].sum() == 0)
                audio += len(x) / sr
                n += 1
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    devs = [d for d in man if d["split"] == "dev"]
    dcpu = dwall = daudio = 0.0
    for d in devs:
        w, sr = sf.read(os.path.join(ROOT, d["audio"]), dtype="float32")
        c0, t0 = time.process_time(), time.perf_counter()
        f0_feats(w)
        dcpu += time.process_time() - c0
        dwall += time.perf_counter() - t0
        daudio += len(w) / sr
    res = dict(method="전량 실측(외삽 아님): rq4_train.f0_feats(parselmouth to_pitch_ac 10 ms → 20 ms·z·유성) 를 발화마다 단일 프로세스로",
               train_pool=dict(n_utts=n, audio_hours=round(audio / 3600, 4), cpu_sec=round(cpu, 1), wall_sec=round(wall, 1),
                               rtf=round(wall / audio, 5), n_all_unvoiced=unvoiced),
               dev=dict(n_utts=len(devs), audio_sec=round(daudio, 1), cpu_sec=round(dcpu, 2), wall_sec=round(dwall, 2), rtf=round(dwall / daudio, 5)),
               total_script_wall_sec=round(time.time() - t_all, 1), note="parquet 디코드 시간은 빼고 f0_feats 호출만 쟀다",
               command="/usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/rq4_f0_cost.py",
               git_commit=subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(res, open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "f0_cost.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
