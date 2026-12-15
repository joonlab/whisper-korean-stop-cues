#!/usr/bin/env python3
"""V2 train 표본 전사 (turn 106, D-V2-4). v1 C0 과 같은 엔진·같은 디코딩.

v1 의 scripts/e2/e2_transcribe.py 는 data/manifest.jsonl 의 ID 만 받는다(매니페스트는 바꾸지 않는다 — 판정기 common()).
그래서 이 스크립트는 e2_transcribe 의 Worker 클래스(같은 파일의 --worker 모드: 모델 로드·발화별 시드·mlx_whisper.transcribe)를
그대로 import 해 쓰고, 발화 목록만 train 캐시에서 넣는다. 설정: stt_config.json decided_profile(B_t0), engine wl3, clean.
hyp 는 원문이라 data/cache/v2_phase2/train_stt/hyp.jsonl 에만. 결과 폴더 results/v2/phase2/train_stt/ 에는 실행 기록만.
usage: /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase2_train_stt.py
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "e2"))
import e2_transcribe as E  # noqa: E402

CACHE = os.path.join(ROOT, "data", "cache", "v2_phase2")
OUTD = os.path.join(ROOT, "results", "v2", "phase2", "train_stt")


def main():
    os.makedirs(os.path.join(CACHE, "train_stt"), exist_ok=True)
    os.makedirs(OUTD, exist_ok=True)
    cfg, prof = E.resolve_profile("B_t0")
    assert cfg["decided_profile"] == "B_t0"
    eng = cfg["engines"]["wl3"]
    items = [json.loads(l) for l in open(os.path.join(CACHE, "train_ref.jsonl"), encoding="utf-8")]
    items = [{"id": d["id"], "audio": d["audio"]} for d in items]
    out = os.path.join(CACHE, "train_stt", "hyp.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if l.strip() and json.loads(l).get("status") == "ok"}
    todo = [it for it in items if it["id"] not in done]
    a = argparse.Namespace(engine="wl3", noise="clean", startup_timeout_s=900, timeout_s=120, profile="B_t0")
    log = open(os.path.join(CACHE, "train_stt", "worker.log"), "a")
    rec = dict(started_at=E.now(), engine_repo=eng["repo"], engine_revision=eng["revision"], profile="B_t0",
               profile_resolved=prof, config_sha256=E.sha256(E.CFG), e2_transcribe_sha256=E.sha256(E.__file__),
               script_sha256=E.sha256(__file__), n_items=len(items), n_resumed_skip=len(done), restarts=0,
               command="/usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- .venv/bin/python scripts/v2/phase2_train_stt.py")
    w, i, n_ok, n_fail, rtf = None, 0, 0, 0, []
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fo:
        while i < len(todo):
            if w is None:
                w = E.Worker(a, prof, eng, log, todo[i])
            else:
                w.send(todo[i])
            row = w.recv(a.timeout_s)
            if row is None:
                w.kill()
                w = None
                rec["restarts"] += 1
                row = E.failed_row(todo[i]["id"], a, "timeout>%ss" % a.timeout_s)
            row["profile"] = "B_t0"
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
            if row.get("status") == "ok":
                n_ok += 1
                rtf.append(row.get("rtf") or 0)
            else:
                n_fail += 1
            i += 1
            if i % 100 == 0:
                print(f"{i}/{len(todo)} ok={n_ok} fail={n_fail} {time.time() - t0:.0f}s", flush=True)
    if w is not None:
        w.close()
    rec.update(finished_at=E.now(), n_ok=n_ok, n_fail=n_fail, wall_s=round(time.time() - t0, 1),
               rtf_median=sorted(rtf)[len(rtf) // 2] if rtf else None)
    json.dump(rec, open(os.path.join(OUTD, "run.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rec[k] for k in ("n_items", "n_ok", "n_fail", "wall_s", "rtf_median")}))


if __name__ == "__main__":
    main()
