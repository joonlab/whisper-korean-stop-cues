#!/usr/bin/env python3
"""V7 (g) 디코딩 설정 기준선 — reports/phase5_plan.md 3.2 절·부록 A (계획 커밋 4840162·85e2e45).

프로파일
  B_t0          : 옛 계약 전사 설정(scripts/e2/stt_config.json B_t0). 연기 시험(옛 hyp 재현)용.
  D1            : stt_config.json A_default(mlx-whisper 0.4.3 기본: 온도 폴백 0~1.0, cr 2.4, logprob −1.0, no_speech 0.6,
                  이전 문맥 조건화 — 한 발화 안의 창 사이에서만, 부록 A.3).
  D2_a<A>_p<P>  : B_t0 + webrtcvad 앞뒤 자르기(공격성 A ∈ {1,3}, 여백 P ms ∈ {150,400}). 규칙은 부록 A.2.
공통: 모델·리비전·language ko·transcribe·fp16·word_timestamps 는 stt_config.json 그대로. 발화마다
      mx.random.seed(int(sha256('e2:'+id)[:8],16)) 후 transcribe(옛 워커와 같다). 첫 발화 1회 워밍업(결과 버림).
      발화당 시간 제한 120 s(초과 시 워커 PID 만 죽이고 failed 행, 재시작).
출력
  results/v2/decode_baseline/<split>/<profile>/<engine>_<noise>/hyp.jsonl
    행: id, engine, noise, profile, hyp, segments[{text, avg_logprob, no_speech_prob, compression_ratio, temperature,
        start, end, seek, n_tokens}], status, error, audio_sec, audio_sec_used, vad_trimmed, vad_reason, wall_s, rtf,
        n_windows, any_fallback
  results/v2/decode_baseline/run_log.jsonl : 셀마다 명령·시작/끝·rc·git_commit·n_ok·n_failed
test 는 results/v2/decode_baseline/dev/selection.json 이 git 에 커밋된 뒤에만 돈다(--split test).
옛 stt/·results/(v2 밖) 에는 쓰지 않는다.

예:
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- \
    <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v7_decode_baseline.py --split dev --profiles D1,D2_a1_p150,...
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import select
import subprocess
import sys
import time
import wave
from pathlib import Path

R = Path(__file__).resolve().parents[2]
CFG = R / "scripts/e2/stt_config.json"
PY = R / ".venv/bin/python"
OUTROOT = R / "results/v2/decode_baseline"
LAYERS = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]
D2_GRID = [(1, 150), (1, 400), (3, 150), (3, 400)]
ALL_PROFILES = ["B_t0", "D1"] + ["D2_a%d_p%d" % g for g in D2_GRID]
FRAME_MS = 30
MIN_KEEP_S = 0.5


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def git_head():
    return subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def resolve(name):
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    prof = dict(cfg["common"])
    base = {"B_t0": "B_t0", "D1": "A_default"}.get(name, "B_t0" if name.startswith("D2_") else None)
    if base is None:
        raise SystemExit("알 수 없는 프로파일: " + name)
    prof.update({k: v for k, v in cfg["profiles"][base].items() if not k.startswith("_")})
    prof["base_profile"] = base
    prof["vad"] = None
    if name.startswith("D2_"):
        a, p = name[3:].split("_")
        prof["vad"] = {"aggressiveness": int(a[1:]), "pad_ms": int(p[1:]), "frame_ms": FRAME_MS, "min_keep_s": MIN_KEEP_S}
    return cfg, prof


def read_wav_i16(path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def vad_trim(a16, vad_cfg):
    """부록 A.2. 반환 (잘린 int16 배열, trimmed?, 사유)."""
    import webrtcvad
    v = webrtcvad.Vad(vad_cfg["aggressiveness"])
    fl = 16000 * vad_cfg["frame_ms"] // 1000
    nfr = len(a16) // fl
    sp = [v.is_speech(a16[k * fl:(k + 1) * fl].tobytes(), 16000) for k in range(nfr)]
    idx = [k for k, s in enumerate(sp) if s]
    if not idx:
        return a16, False, "no_speech_frame"
    pad = 16000 * vad_cfg["pad_ms"] // 1000
    s0 = max(0, idx[0] * fl - pad)
    s1 = min(len(a16), (idx[-1] + 1) * fl + pad)
    if (s1 - s0) / 16000.0 < vad_cfg["min_keep_s"]:
        return a16, False, "kept_lt_min"
    return a16[s0:s1], True, "trimmed" if (s0 > 0 or s1 < len(a16)) else "nothing_to_trim"


def _f(x):
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


# ------------------------------------------------------------------ worker
def worker(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    import mlx_whisper
    from huggingface_hub import snapshot_download
    prof = json.loads(args.profile_json)
    path = snapshot_download(repo_id=args.repo, revision=args.revision)
    temp = tuple(prof["temperature"]) if isinstance(prof["temperature"], list) else prof["temperature"]
    kw = dict(path_or_hf_repo=path, verbose=None, temperature=temp,
              compression_ratio_threshold=prof["compression_ratio_threshold"], logprob_threshold=prof["logprob_threshold"],
              no_speech_threshold=prof["no_speech_threshold"], condition_on_previous_text=prof["condition_on_previous_text"],
              initial_prompt=prof["initial_prompt"], word_timestamps=prof["word_timestamps"],
              language=prof["language"], task=prof["task"], fp16=prof["fp16"])

    def prep(req):
        a16 = read_wav_i16(R / req["audio"])
        if prof["vad"]:
            b16, tr, why = vad_trim(a16, prof["vad"])
        else:
            b16, tr, why = a16, False, None
        return a16, b16.astype("float32") / 32768.0, tr, why

    def run(uid, audio):
        mx.random.seed(int(hashlib.sha256(("e2:" + uid).encode()).hexdigest()[:8], 16))
        t = time.perf_counter()
        res = mlx_whisper.transcribe(audio, **kw)
        return res, time.perf_counter() - t

    first = json.loads(sys.stdin.readline())
    run(first["id"], prep(first)[1])          # 워밍업(결과 버림) — 옛 워커와 같은 순서
    print(json.dumps({"ready": True}), flush=True)
    req = first
    while req is not None:
        row = {"id": req["id"], "engine": args.engine, "noise": args.noise}
        try:
            a16, audio, tr, why = prep(req)
            res, wall = run(req["id"], audio)
            segs = [{"text": s["text"], "avg_logprob": _f(s["avg_logprob"]), "no_speech_prob": _f(s["no_speech_prob"]),
                     "compression_ratio": _f(s["compression_ratio"]), "temperature": _f(s["temperature"]),
                     "start": _f(s["start"]), "end": _f(s["end"]), "seek": int(s["seek"]),
                     "n_tokens": sum(1 for t in s.get("tokens", []) if int(t) < 50257)} for s in res["segments"]]
            sec = len(a16) / 16000.0
            row.update(hyp=res["text"], segments=segs, status="ok", error=None, audio_sec=round(sec, 4),
                       audio_sec_used=round(len(audio) / 16000.0, 4), vad_trimmed=tr, vad_reason=why,
                       wall_s=round(wall, 4), rtf=round(wall / sec, 6), n_windows=len({s["seek"] for s in segs}),
                       any_fallback=any((s["temperature"] or 0) > 0 for s in segs))
        except Exception as e:
            row.update(hyp="", segments=[], status="failed", error="%s: %s" % (type(e).__name__, e))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        line = sys.stdin.readline()
        req = json.loads(line) if line.strip() else None


# ------------------------------------------------------------------ parent
def run_cell(a, split, pname, eng, noise, ids, out, log_path):
    cfg, prof = resolve(pname)
    e = cfg["engines"][eng]
    man = {}
    for l in open(R / "data/manifest.jsonl", encoding="utf-8"):
        x = json.loads(l)
        man[x["id"]] = x
    noisy = {}
    for l in open(R / "data/noisy/manifest_noisy.jsonl", encoding="utf-8"):
        x = json.loads(l)
        noisy[x["id"]] = x
    items = [{"id": i, "audio": man[i]["audio"] if noise == "clean" else noisy[i]["audio"]} for i in ids]
    if out.exists():
        sys.exit("출력이 이미 있다(덮어쓰지 않는다): %s" % out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), str(Path(__file__).resolve()), "--worker", "--repo", e["repo"], "--revision", e["revision"],
           "--engine", eng, "--noise", noise, "--profile-json", json.dumps(prof)]
    wlog = open(out.with_suffix(".worker.log"), "a")
    rec = {"cell": "%s/%s/%s_%s" % (split, pname, eng, noise), "command": " ".join(sys.argv), "start": now(),
           "git_commit": git_head(), "profile_resolved": prof, "engine_repo": e["repo"], "engine_revision": e["revision"],
           "n_items": len(items), "restarts": 0}
    n_ok = n_fail = 0
    p = None
    tmo = float(prof["timeout_s_per_utt"])

    def start(first):
        q = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=wlog, text=True, bufsize=1)
        q.stdin.write(json.dumps(first, ensure_ascii=False) + "\n")
        q.stdin.flush()
        r, _, _ = select.select([q.stdout], [], [], 900)
        if not r or not json.loads(q.stdout.readline() or "{}").get("ready"):
            q.kill()
            raise RuntimeError("워커 시작 실패")
        return q

    with open(out, "w", encoding="utf-8") as fo:
        for k, it in enumerate(items):
            if p is None:
                p = start(it)
            else:
                p.stdin.write(json.dumps(it, ensure_ascii=False) + "\n")
                p.stdin.flush()
            r, _, _ = select.select([p.stdout], [], [], tmo)
            line = p.stdout.readline() if r else ""
            if not line.strip():
                if p.poll() is None:
                    p.kill()
                p.wait(timeout=30)
                p = None
                rec["restarts"] += 1
                row = {"id": it["id"], "engine": eng, "noise": noise, "hyp": "", "segments": [], "status": "failed",
                       "error": "timeout>%.0fs" % tmo}
            else:
                row = json.loads(line)
            row["profile"] = pname
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
            n_ok += row["status"] == "ok"
            n_fail += row["status"] != "ok"
    if p is not None:
        p.stdin.close()
        p.wait(timeout=120)
    rec.update(end=now(), rc=0 if n_fail == 0 else 3, n_ok=n_ok, n_failed=n_fail,
               out=str(out.relative_to(R)), out_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("cell", "n_ok", "n_failed", "restarts", "start", "end")}, ensure_ascii=False), flush=True)
    return n_fail


def selection_committed():
    rel = "results/v2/decode_baseline/dev/selection.json"
    r = subprocess.run(["git", "-C", str(R), "log", "--format=%H", "--", rel], capture_output=True, text=True)
    return bool(r.stdout.strip())


def parent(a):
    if a.split == "test" and not selection_committed():
        sys.exit("dev 선택(selection.json)이 커밋되지 않았다 — test 디코딩 금지(phase5_plan 3.2)")
    split_ids = [json.loads(l)["id"] for l in open(R / "data/manifest.jsonl", encoding="utf-8")
                 if json.loads(l)["split"] == a.split]
    if a.limit:
        split_ids = split_ids[:a.limit]
    root = Path(a.out_root) if a.out_root else OUTROOT / a.split
    log_path = (root if a.out_root else OUTROOT) / "run_log.jsonl"
    layers = [tuple(x.split("_")) for x in a.layers.split(",")] if a.layers else LAYERS
    fails = 0
    for pname in a.profiles.split(","):
        if pname not in ALL_PROFILES:
            sys.exit("프로파일 목록 밖: " + pname)
        for eng, noise in layers:
            fails += run_cell(a, a.split, pname, eng, noise, split_ids, root / pname / ("%s_%s" % (eng, noise)) / "hyp.jsonl",
                              log_path)
    sys.exit(0 if fails == 0 else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--repo"); ap.add_argument("--revision"); ap.add_argument("--profile-json")
    ap.add_argument("--engine"); ap.add_argument("--noise")
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--profiles", default="D1," + ",".join("D2_a%d_p%d" % g for g in D2_GRID))
    ap.add_argument("--layers", default=None, help="예: wl3_clean,wl3t_noisy")
    ap.add_argument("--limit", type=int, default=None, help="연기 시험용: 분할 앞 N 발화")
    ap.add_argument("--out-root", default=None, help="연기 시험 출력 폴더(본 실행에서는 쓰지 않는다)")
    a = ap.parse_args()
    worker(a) if a.worker else parent(a)
