#!/usr/bin/env python3
"""V7 (g) g35fl C2 재교정 — D-V7-2 (D1·D2_a1_p400 × test 4층, 각 1회). 정답(ref)을 읽지 않는다.

옛 C2 경로를 그대로 쓴다:
  템플릿 prompts/correct.txt(sha256 = results/prereg_values.json template.sha256 확인), src/correct/template.render,
  src/correct/gemini_client.GeminiClient.correct(모델 gemini-3.5-flash-lite, temperature 0, maxOutputTokens = prereg_values
  max_output_tokens, 재시도 규칙 동일), src/correct/parse, src/correct/guard.apply(가드 = prereg_values.guard = 0.3),
  src/correct/plan.assemble_runs(runs 행 조립: 실패·파싱 실패·가드 거부면 C0 원문).
옛 실행과 다른 점(전부):
  - 입력 1-best 가 옛 stt/ 가 아니라 results/v2/decode_baseline/test/<profile>/<layer>/hyp.jsonl 의 hyp 다.
  - 로그·저널은 results/v2/llm_logs/ (판정기 common() 이 v2 밖 results/ 의 새 파일을 변경으로 잡으므로), 장부는 results/v2/costs.jsonl.
  - LLM 은 g35fl 하나, 조건은 C2 하나. 제출 순서 = 쌍 키 정렬 후 random.Random(0).shuffle(옛 규칙과 같은 방식).
  - 정지: 이 실행의 누적 Gemini 비용이 $5 를 넘으면 새 제출을 멈춘다(지시문). 옛 정지 ③(실패율 2%)·④(모델 문자열 변화)도 쓴다.
  - 이어 돌리기: 같은 run_id 로그에 최종 행이 있는 쌍은 건너뛴다(같은 쌍을 두 번 부르지 않는다).
출력 runs: results/v2/decode_baseline/test/<profile>/<layer>/c2_g35fl.jsonl
재현: <ROOT>/.venv/bin/python <ROOT>/scripts/v2/v7_recorrect.py --run-id v7g_test_g35fl
"""
import argparse
import collections
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from correct import gemini_client as G  # noqa: E402
from correct import guard as GD  # noqa: E402
from correct import plan as PL  # noqa: E402
from correct import template as T  # noqa: E402

PROFILES = ["D1", "D2_a1_p400"]
LAYERS = [("wl3", "clean"), ("wl3", "noisy"), ("wl3t", "clean"), ("wl3t", "noisy")]
LLM = "g35fl"
COND = "C2_llm_all"
STOP_USD = 5.0
TEST = ROOT / "results/v2/decode_baseline/test"
LOGDIR = ROOT / "results/v2/llm_logs"


def hyp_of(profile, e, n):
    rows = PL.jl(TEST / profile / ("%s_%s" % (e, n)) / "hyp.jsonl")
    return {r["id"]: (r["hyp"] if r.get("status") == "ok" else "") for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    pv = json.loads((ROOT / "results/prereg_values.json").read_text(encoding="utf-8"))
    cap, guard = int(pv["max_output_tokens"]), pv["guard"]
    tpl, tsha = T.load()
    if tsha != pv["template"]["sha256"]:
        sys.exit("템플릿 sha 가 prereg_values 와 다르다")
    if PL.git("status", "--porcelain", "--", "prompts/correct.txt", "src/correct", "scripts/v2/v7_recorrect.py"):
        sys.exit("템플릿·코드에 커밋 안 된 변경 — 호출하지 않는다")
    test_ids = PL.split_ids("test")
    H = {(p, e, n): hyp_of(p, e, n) for p in PROFILES for e, n in LAYERS}
    for k, h in H.items():
        assert sorted(h) == test_ids, ("test 디코딩 행 부족", k, len(h))
    pairs = sorted((p, e, n, i) for p in PROFILES for e, n in LAYERS for i in test_ids)
    random.Random(0).shuffle(pairs)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / ("correct_%s.jsonl" % a.run_id)
    jour = LOGDIR / ("journal_%s.jsonl" % a.run_id)
    done = {}
    for r in PL.jl(log):
        k = (r["profile"], r["engine"], r["noise"], r["utt_id"])
        if k in done:
            raise RuntimeError("같은 쌍 로그 둘: %s" % (k,))
        done[k] = r
    todo = [p for p in pairs if p not in done]
    print("쌍 %d · 끝남 %d · 남음 %d" % (len(pairs), len(done), len(todo)), flush=True)
    stop = {"why": None}
    if not a.assemble_only and todo:
        cli = G.GeminiClient(log, ROOT / "results/v2/costs.jsonl", jour)
        head = PL.git("rev-parse", "HEAD")
        lock = threading.Lock()
        planned = collections.Counter((p, e, n) for p, e, n, _ in pairs)
        failed = collections.Counter()
        seen = {"model": None, "n": 0, "cost": sum(float(r.get("cost_usd") or 0) for r in done.values())}

        def work(p):
            prof, e, n, i = p
            if stop["why"]:
                return
            src = H[(prof, e, n)][i]
            meta = {"cond": COND, "engine": e, "noise": n, "utt_id": i, "split": "test", "run_id": a.run_id,
                    "profile": prof, "prompt_template_sha256": tsha, "prompt_template_path": T.TEMPLATE_PATH,
                    "git_commit": head, "purpose_detail": "V7 (g) D-V7-2 g35fl C2 재교정"}
            row = cli.correct(T.render(tpl, src), src, llm=LLM, max_output_tokens=cap, purpose="correct", meta=meta)
            with lock:
                seen["n"] += 1
                seen["cost"] += float(row.get("cost_usd") or 0)
                if row["status"] == "failed":
                    failed[(prof, e, n)] += 1
                    if failed[(prof, e, n)] > 0.02 * planned[(prof, e, n)]:
                        stop["why"] = stop["why"] or "③ 실패율 > 2%% (%s)" % "/".join((prof, e, n))
                if row["status"] == "ok":
                    seen["model"] = seen["model"] or row["model"]
                    if row["model"] != seen["model"]:
                        stop["why"] = stop["why"] or "④ 모델 문자열 변화 %s → %s" % (seen["model"], row["model"])
                if seen["cost"] > STOP_USD:
                    stop["why"] = stop["why"] or "비용 > $%.0f (누적 $%.4f)" % (STOP_USD, seen["cost"])
                if seen["n"] % 500 == 0:
                    print("%s %d/%d $%.4f" % (G.now_iso(), seen["n"], len(todo), seen["cost"]), flush=True)

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(work, todo))
        print(json.dumps({"called": seen["n"], "cost_run_total": round(seen["cost"], 6), "stop": stop["why"],
                          "wall_s": round(time.time() - t0, 1), "model": seen["model"]}, ensure_ascii=False), flush=True)
        done = {}
        for r in PL.jl(log):
            done[(r["profile"], r["engine"], r["noise"], r["utt_id"])] = r
    if stop["why"] or len(done) != len(pairs):
        print("조립하지 않음: 끝난 쌍 %d / %d, stop=%s" % (len(done), len(pairs), stop["why"]))
        sys.exit(3)
    for prof in PROFILES:
        for e, n in LAYERS:
            logs = {(COND, e, n, LLM, i): done[(prof, e, n, i)] for i in test_ids}
            rows = PL.assemble_runs(COND, e, n, LLM, test_ids, H[(prof, e, n)], logs, guard, GD.apply)
            fn = TEST / prof / ("%s_%s" % (e, n)) / "c2_g35fl.jsonl"
            fn.write_text("".join(json.dumps(dict(r, split="test", profile=prof), ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")
    print("runs 조립 8파일, 가드", guard)


if __name__ == "__main__":
    main()
