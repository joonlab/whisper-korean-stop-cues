#!/usr/bin/env python3
"""V6 (turn 125, V4 인계 3항): RQ3 채점에 넣을 미세조정 체크포인트 목록 results/v2/phase3/models_ft.json 을 만든다.

규칙(prereg/v2_phase3.md §3·§7 «미세조정 연결 가설», v2_phase4.md §4·§8)
  - 대상: 확증 크기(pilot.json plan.confirm_size 의 첫 낱말, 지금 10h) 실행 중 dev_check.json 의 excluded=false 인 것.
    --sizes 로 1h 를 더할 수 있다(기술용, 보조 가설에는 확증 크기만 쓴다).
  - 체크포인트: dev_check.json selected.file(= §4 조기 종료로 고른 best.pt). sha256 을 지금 계산해 적는다.
  - dev_check.json 이 git 에 커밋돼 있어야 한다(채점 전에 제외 판정이 끝났다는 증거). 커밋 해시를 함께 적는다.
  - 확증 크기의 계획 실행(4 조건 × 시드 0·1·2) 중 dev_check 가 없는 것이 있으면 멈춘다(--allow-partial 은 시험용, 출력 이름이 바뀐다).
출력은 채점 전에 커밋한다(phase3_score.py score-ft --split confirm 이 커밋 여부를 확인한다).
usage: /usr/bin/python3 <ROOT>/scripts/v2/rq3_ft_models.py [--sizes 10h] [--allow-partial --out <시험 경로>]
"""
import argparse, hashlib, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COND = ("std", "aux", "f0", "aux_shuf")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", default="results/v2/phase3/models_ft.json")
    a = ap.parse_args()
    pl = json.load(open(os.path.join(ROOT, "results", "v2", "phase5_pilot", "pilot.json"), encoding="utf-8"))
    confirm = pl["plan"]["confirm_size"].split()[0]
    sizes = [s for s in a.sizes.split(",") if s] or list(pl["plan"]["sizes"])   # D-V6-10: 기본 = 계획한 크기 전부(1h·10h)
    if a.allow_partial and a.out == "results/v2/phase3/models_ft.json":
        sys.exit("--allow-partial 은 시험용 — --out 을 다른 곳으로")
    entries, missing = [], []
    for sz in sizes:
        for c in COND:
            for s in pl["plan"]["seeds"]:
                name = f"{c}__{sz}__s{s}"
                dc = os.path.join(ROOT, "results", "v2", "finetune", "runs", name, "dev_check.json")
                if not os.path.isfile(dc):
                    missing.append(name)
                    continue
                d = json.load(open(dc, encoding="utf-8"))
                if d.get("excluded"):   # 제외 → 시드+10 재실행을 찾는다
                    name = f"{c}__{sz}__s{s + 10}"
                    dc = os.path.join(ROOT, "results", "v2", "finetune", "runs", name, "dev_check.json")
                    if not os.path.isfile(dc):
                        missing.append(name)
                        continue
                    d = json.load(open(dc, encoding="utf-8"))
                    if d.get("excluded"):
                        continue        # 재실행도 제외 → 그 조건·크기의 시드 수가 준다(§4)
                rel = os.path.relpath(dc, ROOT)
                h = git("log", "--format=%H", "--reverse", "--", rel).splitlines()
                if not h:
                    sys.exit(f"{rel} 이 커밋되지 않았다 — 제외 판정 커밋이 채점보다 먼저")
                ck = d["selected"]["file"]
                entries.append(dict(name=name, condition=c, size=sz, seed=d["seed"], ckpt=ck, ckpt_sha256=sha(os.path.join(ROOT, ck)),
                                    selected_step=d["selected"]["step"], dev_cer_selected=d["dev_cer_selected"],
                                    dev_check=rel, dev_check_commit=h[0], role=("confirm_size" if sz == confirm else "descriptive")))
    if missing and not a.allow_partial:
        sys.exit(f"dev_check 없는 계획 실행: {missing}")
    out = dict(base="whisper-small (results/v2/phase3/models.json)", confirm_size=confirm, sizes=sizes, entries=entries, missing=missing,
               rule="prereg/v2_phase3.md §3(zeroth_dev·fleurs_dev confirm 만)·§7(확증 크기 × 시드, 시드 평균). 체크포인트 = dev 손실 최저(§4)",
               command="/usr/bin/python3 scripts/v2/rq3_ft_models.py " + " ".join(sys.argv[1:]), git_commit=git("rev-parse", "HEAD"),
               built_at=time.strftime("%F %T"))
    p = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(n=len(entries), missing=missing, out=a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
