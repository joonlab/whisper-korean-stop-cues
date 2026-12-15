#!/usr/bin/env python3
"""V6 학습 뒤 한 줄 파이프라인 (turn 126). 24 학습(+10 포함)이 다 끝난 뒤 사람 없이:

  1 gate      rq4_test_decode.py gate — dev_check 24 커밋·order/pilot/amend_4 커밋 < 지금·학습 안 돎. 실패면 여기서 끝(파일 0)
  2 decode    rq4_test_decode.py run — zeroshot → 확증 체크포인트 hyp/ → 10h 마지막 hyp_last/ (MPS, mps_run.sh, 재개형)
  3 commit    test/hyp·hyp_last·gate_pass·decode_log·decode_guards 커밋(순서 확인의 «test 첫 파일 커밋 시각»이 여기서 생긴다)
  4 metrics   rq4_metrics.py — test/counts·counts_last·runs/*/metrics.json·zeroshot/metrics.json → 커밋
  5 cost      rq4_cost_table.py — cost_table.csv + README → 커밋
  6 stats     rq4_stats.py stats test/counts → stats/rq4_confirm.json, rq4_secondary.py → stats/rq4_secondary_last_ckpt.json → 커밋
  7 models_ft rq3_ft_models.py(24, D-V6-10) → models_ft.json 커밋(채점 전)
  8 rq3score  phase3_score.py score-ft --split confirm 모델마다(10h 먼저, CPU, heavy 잠금, MPS 학습·디코딩이 끝난 뒤) → 커밋
  9 rq3      rq3_ft_analyze.py --split confirm(B=2000) → 커밋
각 단계는 이미 된 것을 건너뛴다. 단계가 실패하면 그 자리에서 멈추고 rc 를 돌려준다.
usage: /usr/bin/python3 <ROOT>/scripts/v2/rq4_post.py [--from gate] [--until rq3] [--plan]   (--plan: 명령만 찍고 아무것도 안 함)
"""
import argparse, glob, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FT = os.path.join(ROOT, "results", "v2", "finetune")
PY = os.path.join(ROOT, ".venv", "bin", "python")
SP = os.path.join(ROOT, "scripts", "v2")
LOCK = ["/usr/bin/python3", os.path.expanduser("~/.claude/skills/relay/scripts/relay_lock.py"), "heavy", "--"]
STAGES = ["gate", "decode", "commit", "metrics", "cost", "stats", "models_ft", "rq3score", "rq3"]
CO = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def run(cmd, plan):
    print("$", " ".join(cmd).replace(ROOT + "/", ""), flush=True)
    if plan:
        return 0
    env = dict(os.environ, RELAY_ROOT=ROOT)
    return subprocess.run(cmd, env=env).returncode


def commit(globs, msg, plan):
    files = sorted({os.path.relpath(p, ROOT) for g in globs for p in glob.glob(os.path.join(ROOT, g), recursive=True) if os.path.isfile(p)})
    files = [f for f in files if not f.endswith((".tmp", "progress.json", "driver.lock"))]
    print(f"$ git commit ({len(files)} 파일): {msg}")
    if plan or not files:
        return 0
    lst = os.path.join(FT, ".commit_list.txt")
    open(lst, "w").write("\n".join(files) + "\n")
    r1 = subprocess.run(["git", "-C", ROOT, "add", f"--pathspec-from-file={lst}"]).returncode
    if r1:
        return r1
    if not subprocess.run(["git", "-C", ROOT, "diff", "--cached", "--quiet", f"--pathspec-from-file={lst}"]).returncode:
        return 0   # 바뀐 것 없음
    return subprocess.run(["git", "-C", ROOT, "commit", "-q", "-m", msg + CO, f"--pathspec-from-file={lst}"]).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", default="gate", choices=STAGES)
    ap.add_argument("--until", default="rq3", choices=STAGES)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    todo = STAGES[STAGES.index(a.frm):STAGES.index(a.until) + 1]
    log = os.path.join(FT, "post_pipeline.log")
    import shutil
    for st in todo:
        t0 = time.time()
        fg = shutil.disk_usage(ROOT).free / 2**30
        if not a.plan and fg < 20.0:   # turn 132: 단계마다 여유를 재고 20 GiB 아래면 멈춤(지우거나 옮기지 않는다)
            print(f"멈춤: {st} 앞 디스크 여유 {fg:.1f} GiB < 20 GiB")
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(stage=st, rc=4, reason=f"disk {fg:.1f} GiB < 20", at=time.strftime("%F %T")), ensure_ascii=False) + "\n")
            return 4
        if st == "gate":
            rc = run(["/usr/bin/python3", os.path.join(SP, "rq4_test_decode.py"), "gate"], False)   # 게이트는 --plan 이어도 실제로 본다(파일 안 씀)
            if rc and not a.plan:
                print("게이트 실패 — 끝(파일 0)")
                return rc
            if a.plan:
                print(f"(계획 모드: 게이트 rc={rc}, 아래는 통과했을 때 돌 명령)")
                rc = 0
        elif st == "decode":
            rc = run(["/usr/bin/python3", os.path.join(SP, "rq4_test_decode.py"), "run"], a.plan)
        elif st == "commit":
            rc = commit(["results/v2/finetune/test/hyp/*.jsonl", "results/v2/finetune/test/hyp_last/*.jsonl", "results/v2/finetune/test/gate_pass.json",
                         "results/v2/finetune/test/decode_log.jsonl", "results/v2/finetune/decode_guards/*.json"],
                        "V6 test 디코딩: zeroshot·확증 체크포인트 hyp/·10h 마지막 hyp_last/ (게이트 통과 뒤)", a.plan)
        elif st == "metrics":
            rc = run([PY, os.path.join(SP, "rq4_metrics.py")], a.plan) or commit(
                ["results/v2/finetune/test/counts/*.jsonl", "results/v2/finetune/test/counts_last/*.jsonl", "results/v2/finetune/runs/*/metrics.json",
                 "results/v2/finetune/zeroshot/metrics.json"], "V6 metrics.json(test, 확증 체크포인트, clean+noisy 합산, D-V6-2)·counts", a.plan)
        elif st == "cost":
            rc = run(["/usr/bin/python3", os.path.join(SP, "rq4_cost_table.py")], a.plan) or commit(
                ["results/v2/finetune/cost_table.csv", "results/v2/finetune/cost_table.README.md"], "V6 cost_table.csv(§7)", a.plan)
        elif st == "stats":
            os.makedirs(os.path.join(FT, "stats"), exist_ok=True) if not a.plan else None
            rc = run([PY, os.path.join(SP, "rq4_stats.py"), "stats", os.path.join(FT, "test", "counts"), os.path.join(FT, "stats", "rq4_confirm.json"),
                      "--split", "test"], a.plan) or run([PY, os.path.join(SP, "rq4_secondary.py")], a.plan) or commit(
                ["results/v2/finetune/stats/*.json"], "V6 RQ4 확증 통계(rq4_stats.py)·amend_4 2차 기술·기제 점검 요약", a.plan)
        elif st == "models_ft":
            mf = os.path.join(ROOT, "results", "v2", "phase3", "models_ft.json")
            rc = 0 if os.path.isfile(mf) else run(["/usr/bin/python3", os.path.join(SP, "rq3_ft_models.py")], a.plan)
            rc = rc or commit(["results/v2/phase3/models_ft.json"], "V6 RQ3 models_ft.json(24, 경로·sha256 — 채점 전, D-V6-10)", a.plan)
        elif st == "rq3score":
            mf = os.path.join(ROOT, "results", "v2", "phase3", "models_ft.json")
            ents = json.load(open(mf, encoding="utf-8"))["entries"] if os.path.isfile(mf) else []
            ents = sorted(ents, key=lambda e: (e["role"] != "confirm_size",))   # 10h(주 판) 먼저
            rc = 0
            for e in ents:
                if os.path.isfile(os.path.join(ROOT, "results", "v2", "phase3", "ft", f"scores_{e['name']}.csv")):
                    continue
                rc = run(LOCK + [PY, os.path.join(SP, "phase3_score.py"), "score-ft", "--ft", e["name"], "--split", "confirm",
                                 "--confirm-i-understand"], a.plan)
                if rc:
                    break
            rc = rc or commit(["results/v2/phase3/ft/scores_*.csv", "results/v2/phase3/ft/ref_scores_*.csv", "results/v2/phase3/ft/score_runs.jsonl"],
                              "V6 RQ3 미세조정 confirm 채점(CPU, zeroth_dev·fleurs_dev)", a.plan)
        elif st == "rq3":
            rc = run(LOCK + [PY, os.path.join(SP, "rq3_ft_analyze.py"), "--split", "confirm"], a.plan) or commit(
                ["results/v2/phase3/ft/rq3_ft_cue_weights.json"], "V6 RQ3 미세조정 단서 비중(시드 평균, 보조 가설 10h 주 판)", a.plan)
        if not a.plan:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(stage=st, rc=rc, sec=round(time.time() - t0, 1), free_gib=round(fg, 1), at=time.strftime("%F %T")), ensure_ascii=False) + "\n")
        if rc:
            print(f"멈춤: {st} rc={rc}")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
