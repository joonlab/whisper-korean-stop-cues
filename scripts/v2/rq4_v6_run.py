#!/usr/bin/env python3
"""V6 실행 래퍼 — D-V5-15 시작 규칙 (turn 123).

1. 시작 조건 두 가지를 모두 만족할 때만 시작한다(D-V5-19·20, turn 124):
   (a) 시스템 wired(vm_stat «Pages wired down», guard_run.py 와 같은 값) ≤ --wired-max(기본 13 GB)
   (b) 이 연구 루트의 다른 MPS 실행이 없다: 명령줄에 이 루트의 scripts/v2/rq4_train.py, 또는 scripts/v2/phase3_score.py 와
       «--backend mps» 가 함께 든 프로세스(자기 자신과 자기 자손 제외).
   만족하지 않으면 --interval(60 s)마다 다시 잰다. --max-wait(기본 6 h)를 넘기면 **시작하지 않고** launch.json 에
   start_reason = blocked_wired 또는 blocked_samerun 으로 남긴 뒤 rc=3 으로 끝난다(V6 감독이 판단). 강제 시작은 없다.
   대기 시간은 실행별로 launch.json waited_sec 에 남긴다(학습 GPU 시간에는 넣지 않는다).
2. tools/mps_guard/mps_run.sh <guard> -- .venv/bin/python scripts/v2/rq4_train.py <인자…> 를 부른다(heavy 잠금·가드는 mps_run.sh 가 건다).
3. 가드가 죽이면(rc=99) 같은 설정 재시도 금지(박준 규칙)이므로, 마이크로 배치만 b2×8(유효 16 그대로)로 바꿔 **한 번만** 다시 한다.
   guard 파일 이름에 _retry_b2x8, 곡선·run 이름에도 같은 꼬리. 다시 해도 rc=99 면 멈추고 기록만 한다.
기록: <run_dir>/launch.json (기다린 시간·wired 표본·시도별 rc·명령). 래퍼는 표준 라이브러리만 쓴다(/usr/bin/python3).

usage:
  /usr/bin/python3 scripts/v2/rq4_v6_run.py --guard results/v2/finetune/runs/<run>/guard.json --run-dir results/v2/finetune/runs/<run> \
      -- --condition std --size 1h --seed 0 ... (rq4_train.py 인자, --batch/--accum 은 넣지 않는다: 래퍼가 4×4 로 정한다)
  시험: --dry-run (학습 명령은 실행하지 않고 기다림 경로만 돈다)
"""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    return int(re.search(r"Pages wired down:\s+(\d+)", out).group(1)) * page / 1e9


def same_research_mps():
    """이 연구 루트의 다른 MPS 실행(rq4_train.py, phase3_score.py --backend mps). 자기와 자기 자손·조상은 뺀다."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True).stdout  # 바이트: 다른 프로세스 명령줄에 UTF-8 아닌 바이트가 있다
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    me = os.getpid()
    parent = {p: pp for p, pp, _ in rows}
    anc, x = set(), me
    while x in parent and x not in anc:
        anc.add(x)
        x = parent[x]
    def mine(p):
        y, seen = p, set()
        while y in parent and y not in seen:
            if y == me:
                return True
            seen.add(y)
            y = parent[y]
        return False
    hits = []
    for p, _pp, cmd in rows:
        if p in anc or mine(p):
            continue
        import unicodedata
        keys = {unicodedata.normalize(f, os.path.join(ROOT, "scripts", "v2", n)).encode() for f in ("NFC", "NFD") for n in ("rq4_train.py", "phase3_score.py")}
        a = any(k in cmd for k in keys if k.endswith(b"rq4_train.py"))
        b = any(k in cmd for k in keys if k.endswith(b"phase3_score.py")) and b"--backend mps" in cmd
        if (a or b) and b"grep" not in cmd:
            hits.append(dict(pid=p, cmd=cmd[:200].decode("utf-8", "replace")))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--wired-max", type=float, default=13.0)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--max-wait", type=float, default=21600.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log-name", default="", help="launch 기록 파일 이름(기본 launch.json, dry-run 은 launch_dryrun.json)")
    ap.add_argument("--execute-in-dry-run", action="store_true", help="시험용: dry-run 기록 이름을 쓰되 학습 명령은 실제로 실행(무학습 --max-steps 0 확인용)")
    ap.add_argument("--dry-run-first-rc", type=int, default=None, help="시험용: dry-run 첫 시도의 rc 를 이 값으로(99 면 재시도 경로 확인)")
    ap.add_argument("--dry-run-retry-rc", type=int, default=None, help="시험용: dry-run 재시도(b2×8)의 rc(99 면 «두 번 kill» 경로 확인, turn 125)")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    targs = a.train_args[1:] if a.train_args[:1] == ["--"] else a.train_args
    assert "--batch" not in targs and "--accum" not in targs, "마이크로 배치는 래퍼가 정한다(D-V5-11·15)"
    run_dir = os.path.join(ROOT, a.run_dir) if not os.path.isabs(a.run_dir) else a.run_dir
    os.makedirs(run_dir, exist_ok=True)
    log = dict(rule="D-V5-15·19·20", wired_max_gb=a.wired_max, interval_sec=a.interval, max_wait_sec=a.max_wait, samples=[], attempts=[],
               started=time.strftime("%Y-%m-%dT%H:%M:%S"), dry_run=a.dry_run)
    t0 = time.time()
    while True:
        w = wired_gb()
        busy = same_research_mps()
        log["samples"].append(dict(t=round(time.time() - t0, 1), wired_gb=round(w, 2), same_research_mps=busy))
        if w <= a.wired_max and not busy:
            log["start_reason"] = "ok"
            break
        if time.time() - t0 >= a.max_wait:
            log["start_reason"] = "blocked_samerun" if busy else "blocked_wired"
            break
        why = f"같은 연구 MPS 실행 {[b['pid'] for b in busy]}" if busy else f"wired {w:.1f} GB > {a.wired_max}"
        print(f"[v6_run] {why} — {a.interval:.0f}s 뒤 다시", flush=True)
        time.sleep(a.interval)
    log["waited_sec"] = round(time.time() - t0, 1)
    log["waited_note"] = "대기 시간은 V6 벽시계 보고에 넣고 학습 GPU 시간에는 넣지 않는다(D-V5-19)"
    if log["start_reason"].startswith("blocked"):
        log["final_rc"] = 3
        log["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        json.dump(log, open(os.path.join(run_dir, a.log_name or ("launch.json" if not a.dry_run else "launch_dryrun.json")), "w"), ensure_ascii=False, indent=1)
        print(json.dumps({k: log[k] for k in ("start_reason", "waited_sec", "final_rc")}, ensure_ascii=False))
        sys.exit(3)

    def attempt(batch, accum, suffix):
        g = a.guard if not suffix else a.guard.replace(".json", f"{suffix}.json")
        args = list(targs)
        if suffix:  # run 이름·곡선 파일에 꼬리
            for k in ("--run", "--curve"):
                if k in args:
                    i = args.index(k) + 1
                    args[i] = args[i].replace(".json", f"{suffix}.json") if args[i].endswith(".json") else args[i] + suffix
        cmd = ["bash", os.path.join(ROOT, "tools", "mps_guard", "mps_run.sh"), g, "--",
               os.path.join(ROOT, ".venv", "bin", "python"), os.path.join(ROOT, "scripts", "v2", "rq4_train.py"),
               *args, "--batch", str(batch), "--accum", str(accum)]
        rec = dict(batch=batch, accum=accum, guard=g, cmd=" ".join(cmd).replace(ROOT + "/", ""), wired_at_start_gb=round(wired_gb(), 2))
        if a.dry_run and not a.execute_in_dry_run:
            rec["rc"] = a.dry_run_first_rc if not suffix else a.dry_run_retry_rc
        else:
            rec["rc"] = subprocess.run(cmd).returncode
        log["attempts"].append(rec)
        return rec["rc"]

    rc = attempt(4, 4, "")
    if rc == 99:
        log["retry_reason"] = "가드 kill(rc=99) — 같은 설정 재시도 금지, 마이크로 배치 b2×8 로 한 번(D-V5-15)"
        rc = attempt(2, 8, "_retry_b2x8")
    log["final_rc"] = rc
    log["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(log, open(os.path.join(run_dir, a.log_name or ("launch.json" if not a.dry_run else "launch_dryrun.json")), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: log[k] for k in ("start_reason", "waited_sec", "final_rc")}, ensure_ascii=False))
    sys.exit(0 if rc in (0, None) else rc)


if __name__ == "__main__":
    main()
