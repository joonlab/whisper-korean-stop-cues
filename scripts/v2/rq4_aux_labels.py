#!/usr/bin/env python3
"""RQ4 aux·aux_shuf 프레임 라벨 (turn 121). prereg/v2_phase4.md §4 «보조 헤드 라벨».

§4 원문: 학습 발화를 korean_mfa 로 정렬한 표면 음소를 넓힌 음소판 대응표(phase2_measure.py STOP_CAT + EXT_CAT, 커밋 afd7491)로
         범주에 맞춘다. 폐쇄~VOT 끝 구간 프레임에 그 범주, 나머지는 «해당 없음».
구현(이 파일에서 고정):
  - 정렬: V2 와 같은 설정(phase2_measure.align): .lab = phase1_lib.normalize(정답), mfa align korean_mfa korean_mfa --clean --num_jobs 8.
  - 범주: strip_mod(음소) 를 STOP_CAT ∪ EXT_CAT 에서 찾는다 → lenis 0 · aspirated 1 · fortis 2. 그 밖의 프레임 3(해당 없음).
  - 폐쇄 시작 = MFA 음소 시작.
  - VOT 끝 = 다음 음소가 모음(phase2_measure.is_voc)인 파열음은 V2 랜드마크 A v2 의 유성 시작(phase2_lib.landmark_a, 창·탐색 끝은
    phase2_measure.measure_utt 와 같음: [시작−20 ms, 모음 시작+30 ms], search_end = 모음 시작+80 ms, 화자별 F0 범위 spk_range).
    랜드마크가 실패하거나(no_burst·no_voicing) 뒤가 모음이 아니면(종성·자음 앞) MFA 음소 끝을 쓴다. 어느 쪽을 썼는지 센다.
    구간 끝 = max(MFA 음소 끝, 유성 시작) — 유성 시작이 MFA 경계보다 앞이면 음소 끝까지는 그 범주로 둔다.
  - 프레임: 인코더 프레임 k = [20k ms, 20(k+1) ms), 중심이 구간 안이면 그 범주. 오디오 길이 밖 프레임은 −100(무시). 길이 1500.
  - 정렬 실패 발화(TextGrid 없음): 오디오 안 프레임 전부 3, 실패 수 기록.
  - aux_shuf: 크기별 고정 완전 순열(시드 문자열 "20261126:aux_shuf:<크기>", 부분집합 ID 정렬 순서 위의 순열), 학습 시드와 무관.
단계 (heavy 잠금 안에서, MPS 학습과 겹치지 않게):
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/rq4_aux_labels.py --size 1h --align
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/rq4_aux_labels.py --size 1h --labels [--workers 8]
  .venv/bin/python scripts/v2/rq4_aux_labels.py --size 1h --perm
출력: data/cache/v2_rq4_aux/<크기>/(wav·corpus·aligned·labels/*.npy, git 제외) · results/v2/phase5_pilot/aux_labels_<크기>/{align_cost.json, labels_summary.json, labels_sha256.txt, aux_shuf_perm.json}
"""
import argparse, glob, hashlib, io, json, os, random, re, subprocess, sys, time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MFA_BIN = os.path.expanduser("~/miniconda3/envs/mfa312/bin")
N_FRAMES = 1500
CLS = {"lenis": 0, "aspirated": 1, "fortis": 2}
NONE = 3


def git_commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts/v2/rq4_aux_labels.py"],
                       capture_output=True, text=True).stdout.strip()
    return r + ("-dirty" if d else "")


def paths(size):
    c = os.path.join(ROOT, "data", "cache", "v2_rq4_aux", size)
    o = os.path.join(ROOT, "results", "v2", "phase5_pilot", f"aux_labels_{size}")
    return c, o


def subset_ids(size):
    return [l.strip() for l in open(os.path.join(ROOT, "results", "v2", "phase5_pilot", f"subset_{size}_ids.txt")) if l.strip()]


def stage_align(size, num_jobs):
    import pyarrow.parquet as pq
    import soundfile as sf
    import phase1_lib as P1
    cache, out = paths(size)
    ids = subset_ids(size)
    want = set(ids)
    corpus = os.path.join(cache, "corpus")
    t0 = time.time()
    n = 0
    for pf in sorted(glob.glob(os.path.join(ROOT, "data", "raw", "kresnik__zeroth_korean", "data", "train-*.parquet"))):
        for b in pq.ParquetFile(pf).iter_batches(batch_size=256, columns=["id", "speaker_id", "audio", "text"]):
            for r in b.to_pylist():
                if r["id"] not in want:
                    continue
                spk = str(r["speaker_id"])
                os.makedirs(os.path.join(corpus, spk), exist_ok=True)
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
                sf.write(os.path.join(corpus, spk, f"zeroth_{r['id']}.wav"), x, sr, subtype="PCM_16")
                open(os.path.join(corpus, spk, f"zeroth_{r['id']}.lab"), "w", encoding="utf-8").write(P1.normalize(r["text"]))
                n += 1
    prep_sec = time.time() - t0
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PATH=MFA_BIN + ":/usr/bin:/bin:/usr/sbin:/sbin")
    cmd = ["/usr/bin/time", "-l", os.path.join(MFA_BIN, "mfa"), "align", corpus, "korean_mfa", "korean_mfa",
           os.path.join(cache, "aligned"), "--clean", "--num_jobs", str(num_jobs), "--overwrite"]
    import threading
    import psutil
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    seen, stop = {}, threading.Event()

    def sampler():  # 1초마다 모든 자손 프로세스의 누적 CPU 시간(user+sys)을 pid 별 최신값으로 기록
        while not stop.is_set():
            try:
                for c in psutil.Process(proc.pid).children(recursive=True):
                    try:
                        ct = c.cpu_times()
                        seen[c.pid] = ct.user + ct.system
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            stop.wait(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    _, tl = proc.communicate()
    stop.set()
    th.join()
    wall = time.time() - t0
    r = subprocess.CompletedProcess(cmd, proc.returncode, "", tl)
    def grab(pat):
        m = re.search(pat, tl)
        return float(m.group(1)) if m else None
    user, sys_ = grab(r"([\d.]+) user"), grab(r"([\d.]+) sys")
    rss = grab(r"(\d+)\s+maximum resident set size")
    tgs = glob.glob(os.path.join(cache, "aligned", "*", "*.TextGrid"))
    audio_h = sum(sf.info(p).duration for p in glob.glob(os.path.join(corpus, "*", "*.wav"))) / 3600
    res = dict(size=size, n_utts=n, n_textgrids=len(tgs), n_failed=n - len(tgs), fail_rate=round((n - len(tgs)) / n, 5),
               audio_hours=round(audio_h, 4), prep_sec=round(prep_sec, 1), mfa_rc=r.returncode, mfa_wall_sec=round(wall, 1),
               mfa_user_cpu_sec=user, mfa_sys_cpu_sec=sys_, mfa_cpu_sec=None if user is None else round(user + (sys_ or 0), 1),
               mfa_max_rss_bytes=rss, num_jobs=num_jobs,
               psutil_sampled_cpu_sec=round(sum(seen.values()), 1), psutil_n_descendants=len(seen),
               cpu_check_note="psutil 은 1초마다 자손 프로세스 누적 CPU 를 읽은 하한(1초 안에 끝난 프로세스·마지막 1초 몫은 빠짐). /usr/bin/time 값이 이보다 크거나 같으면 자식이 포함된 것",
               note="/usr/bin/time -l 의 user·sys 는 mfa 와 그 자식 프로세스(기다린 것)의 합. CPU 시간 외삽은 오디오 시간에 비례한다고 가정",
               mfa_cmd="mfa align <cache>/corpus korean_mfa korean_mfa <cache>/aligned --clean --num_jobs %d --overwrite" % num_jobs,
               command=f".venv/bin/python scripts/v2/rq4_aux_labels.py --size {size} --align", git_commit=git_commit(),
               ended=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if user is not None:
        full_h = 30.5028
        res["extrapolate_full_30.50h"] = dict(wall_sec=round(wall / audio_h * full_h, 0), cpu_sec=round((user + (sys_ or 0)) / audio_h * full_h, 0),
                                              assumption="1h 실측을 오디오 시간 비례로 늘린 값. MFA 시작 비용(모델 적재)을 비례로 늘리므로 상한 쪽")
    json.dump(res, open(os.path.join(out, "align_cost.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(out, "mfa_align_stderr_tail.log"), "w").write(tl[-5000:].replace(ROOT, "<ROOT>"))
    print(json.dumps({k: res[k] for k in ("n_utts", "n_failed", "mfa_rc", "mfa_wall_sec", "mfa_cpu_sec")}, ensure_ascii=False))


def _spk_job(args):
    import phase2_measure as M
    return M.spk_range(args)


def _utt_job(args):
    uid, wav, tg, rng = args
    import parselmouth
    import soundfile as sf
    import phase2_lib as L
    import phase2_measure as M
    cat_map = dict(M.STOP_CAT)
    cat_map.update(M.EXT_CAT)
    x, sr = sf.read(wav, dtype="float64")
    n_valid = min(N_FRAMES, int(len(x) / sr / 0.02))
    lab = np.full(N_FRAMES, -100, dtype="int64")
    lab[:n_valid] = NONE
    st = Counter()
    if not os.path.exists(tg):
        st["align_failed"] += 1
        return uid, lab, st
    phones = L.read_tiers(tg).get("phones", [])
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    centers = (np.arange(n_valid) + 0.5) * 0.02
    for i, (a, b, ph) in enumerate(phones):
        if not ph:
            continue
        cat = cat_map.get(M.strip_mod(ph))
        if not cat:
            continue
        st["stops"] += 1
        st["cat_" + cat] += 1
        end = b
        if i + 1 < len(phones) and M.is_voc(phones[i + 1][2]):
            vstart = phones[i + 1][0]
            A = L.landmark_a(x, sr, a - 0.02, vstart + 0.03, snd=snd, floor=rng["floor"], ceiling=rng["ceiling"], search_end=vstart + 0.08)
            if A.get("onset"):
                end = max(b, A["onset"])
                st["vot_end_landmark"] += 1
            else:
                st["vot_end_mfa_fail_" + (A.get("fail") or "x")] += 1
        else:
            st["vot_end_mfa_not_prevocalic"] += 1
        m = (centers >= a) & (centers < end)
        if (lab[:n_valid][m] != NONE).any():
            st["frame_overlap"] += int((lab[:n_valid][m] != NONE).sum())
        lab[:n_valid][m] = CLS[cat]
        if not m.any():
            st["stop_no_frame"] += 1
    return uid, lab, st


def stage_labels(size, workers, align_from=None, label_dir="labels", out_suffix=""):
    from multiprocessing import Pool
    cache, out = paths(size)
    out = out + out_suffix
    src_cache = paths(align_from)[0] if align_from else cache
    ids = subset_ids(size)
    corpus = os.path.join(src_cache, "corpus")
    items = []
    for i in ids:
        spk = i.split("_")[0]
        items.append((f"zeroth_{i}", os.path.join(corpus, spk, f"zeroth_{i}.wav"),
                      os.path.join(src_cache, "aligned", spk, f"zeroth_{i}.TextGrid"), spk))
    t0 = time.time()
    by_spk = {}
    for uid, wav, tg, spk in items:
        by_spk.setdefault(spk, []).append(dict(id=uid, audio=os.path.relpath(wav, ROOT)))
    with Pool(min(workers, len(by_spk))) as p:
        rngs = dict(p.map(_spk_job, list(by_spk.items())))
    with Pool(workers) as p:
        res = p.map(_utt_job, [(uid, wav, tg, rngs[spk]) for uid, wav, tg, spk in items])
    sec = time.time() - t0
    ldir = os.path.join(cache, label_dir)
    os.makedirs(ldir, exist_ok=True)
    tot, frames = Counter(), Counter()
    shas = []
    for uid, lab, st in res:
        p = os.path.join(ldir, uid + ".npy")
        np.save(p, lab)
        shas.append(f"{hashlib.sha256(lab.tobytes()).hexdigest()}  {uid}")
        tot.update(st)
        for v, c in zip(*np.unique(lab, return_counts=True)):
            frames[int(v)] += int(c)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "labels_sha256.txt"), "w").write("\n".join(shas) + "\n")
    agg = hashlib.sha256("\n".join(shas).encode()).hexdigest()
    valid = sum(c for v, c in frames.items() if v != -100)
    summ = dict(size=size, n_utts=len(res), label_dir=os.path.relpath(ldir, ROOT), labels_sha256_of_list=agg,
                counts=dict(tot), frames={str(k): v for k, v in sorted(frames.items())},
                frame_share={k: round(frames[v] / valid, 5) for k, v in (("lenis", 0), ("aspirated", 1), ("fortis", 2), ("none", 3))},
                speaker_f0_range=rngs, sec=round(sec, 1), workers=workers,
                vot_end_rule="max(MFA 음소 끝, 랜드마크 A v2 유성 시작); 모음 앞이 아니거나 실패면 MFA 음소 끝",
                alignment_source=os.path.relpath(os.path.join(src_cache, "aligned"), ROOT),
                command=f".venv/bin/python scripts/v2/rq4_aux_labels.py --size {size} --labels --workers {workers}", git_commit=git_commit())
    json.dump(summ, open(os.path.join(out, "labels_summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summ[k] for k in ("n_utts", "counts", "frame_share", "sec")}, ensure_ascii=False))


def stage_compare(size, da, db):
    _, out = paths(size)
    ids = [f"zeroth_{i}" for i in subset_ids(size)]
    same = tot = utt_same = 0
    per_cls = Counter()
    for u in ids:
        x = np.load(os.path.join(ROOT, da, u + ".npy"))
        y = np.load(os.path.join(ROOT, db, u + ".npy"))
        m = (x != -100) | (y != -100)
        same += int((x[m] == y[m]).sum())
        tot += int(m.sum())
        utt_same += int((x == y).all())
        for c in range(4):
            per_cls[f"a{c}_b{c}"] += int(((x == c) & (y == c)).sum())
            per_cls[f"a{c}"] += int((x == c).sum())
    res = dict(size=size, dir_a=da, dir_b=db, frame_agreement=round(same / tot, 6), n_frames=tot,
               utts_identical=utt_same, n_utts=len(ids),
               class_agreement={c: round(per_cls[f"a{c}_b{c}"] / per_cls[f"a{c}"], 5) if per_cls[f"a{c}"] else None for c in range(4)},
               command=f".venv/bin/python scripts/v2/rq4_aux_labels.py --size {size} --compare {da} {db}", git_commit=git_commit())
    json.dump(res, open(os.path.join(out, "labels_compare.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("frame_agreement", "utts_identical", "n_utts", "class_agreement")}, ensure_ascii=False))


def stage_shuf_dist(size, label_dir):
    """aux_shuf 표적(rq4_train.aux_target 과 같은 규칙: 순열로 남의 라벨 열, 길이는 «해당 없음»으로 채우거나 자름)의 범주 비율을 참 라벨과 비교."""
    _, out = paths(size)
    pj = json.load(open(os.path.join(out, "aux_shuf_perm.json")))
    ids = [f"zeroth_{i}" for i in subset_ids(size)]
    lab = {u: np.load(os.path.join(ROOT, label_dir, u + ".npy")) for u in ids}
    true_c, shuf_c = Counter(), Counter()
    same_frames = tot = 0
    for u in ids:
        y = lab[u]
        n_valid = int((y != -100).sum())
        src = lab[pj["map"][u]]
        ys = src[src != -100]
        t = np.full(N_FRAMES, -100, dtype="int64")
        k = min(n_valid, len(ys))
        t[:n_valid] = NONE
        t[:k] = ys[:k]
        for c in range(4):
            true_c[c] += int((y == c).sum())
            shuf_c[c] += int((t == c).sum())
        m = y != -100
        same_frames += int((y[m] == t[m]).sum())
        tot += int(m.sum())
    tt, ts = sum(true_c.values()), sum(shuf_c.values())
    names = ("lenis", "aspirated", "fortis", "none")
    res = dict(size=size, label_dir=label_dir, perm_sha256=pj["map_sha256"],
               true_share={names[c]: round(true_c[c] / tt, 5) for c in range(4)},
               shuf_share={names[c]: round(shuf_c[c] / ts, 5) for c in range(4)},
               frame_agreement_true_vs_shuf=round(same_frames / tot, 5),
               chance_agreement=round(sum((true_c[c] / tt) * (shuf_c[c] / ts) for c in range(4)), 5),
               note="범주 비율이 같고(분포 유지), 프레임 일치율이 우연 일치율과 비슷하면(음향 대응 없음) §4 의 설계대로다",
               command=f".venv/bin/python scripts/v2/rq4_aux_labels.py --size {size} --shuf-dist {label_dir}", git_commit=git_commit())
    json.dump(res, open(os.path.join(out, "aux_shuf_dist.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


def derangement(n, seed):
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def stage_perm(size):
    _, out = paths(size)
    ids = [f"zeroth_{i}" for i in subset_ids(size)]
    seed = f"20261126:aux_shuf:{size}"
    p = derangement(len(ids), seed)
    mp = {ids[k]: ids[p[k]] for k in range(len(ids))}
    body = json.dumps(mp, ensure_ascii=False, sort_keys=True)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(size=size, seed=seed, rule="부분집합 ID 정렬 순서 위의 고정 완전 순열. 발화 i 는 mp[i] 의 라벨 열을 받는다(길이는 «해당 없음»으로 채우거나 자름). 학습 시드와 무관",
                   n=len(ids), n_fixed_points=sum(1 for k, v in mp.items() if k == v), map=mp,
                   map_sha256=hashlib.sha256(body.encode()).hexdigest(),
                   command=f".venv/bin/python scripts/v2/rq4_aux_labels.py --size {size} --perm", git_commit=git_commit()),
              open(os.path.join(out, "aux_shuf_perm.json"), "w"), ensure_ascii=False, indent=1)
    print("perm", len(ids), hashlib.sha256(body.encode()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1h", choices=["1h", "10h", "full"])
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--perm", action="store_true")
    ap.add_argument("--num-jobs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--align-from", default=None, help="다른 크기의 정렬(예: full)을 써서 라벨을 만든다")
    ap.add_argument("--label-dir", default="labels")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--shuf-dist", default=None, help="aux_shuf 표적 범주 비율 점검(라벨 디렉터리)")
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), help="두 라벨 디렉터리(ROOT 기준)의 같은 발화 프레임 일치율")
    a = ap.parse_args()
    if a.align:
        stage_align(a.size, a.num_jobs)
    if a.labels:
        stage_labels(a.size, a.workers, a.align_from, a.label_dir, a.out_suffix)
    if a.shuf_dist:
        stage_shuf_dist(a.size, a.shuf_dist)
    if a.compare:
        stage_compare(a.size, *a.compare)
    if a.perm:
        stage_perm(a.size)


if __name__ == "__main__":
    main()
