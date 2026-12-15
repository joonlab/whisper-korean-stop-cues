"""V9 2라운드 ② 음성학 검수자: Gemini API 단발 호출 (turn 155, v9_gemini_review.py 의 2라운드판).

  canary <out.json>                    카나리(도구 없음, 프롬프트만)
  review <materialized_dir> <out.json> 검토(프롬프트 + 입력 파일 텍스트 + PNG 3장)

- 키는 ~/.config/stt-exp/keys.env 에서 코드로 읽는다. 출력·로그에 넣지 않는다.
- 요청 본문 전체(키 제외)·응답·usageMetadata·modelVersion 을 out.json 과
  results/v2/llm_logs/phase9r2_phon.jsonl 에 남긴다. 이 요청 본문이 맥락 차단의 증거다(API 에는 보낸 것만 들어간다).
- 비용 = usage × 공식 단가(ref/pricing.md, gemini-3.8-flash Standard: 입력 $0.75 / 출력(사고 포함) $3.75 per 1M).
실행: /usr/bin/python3 -I <루트>/scripts/v2/v9_gemini_review.py review <dir> <out.json>
"""
import base64
import datetime as dt
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemini-3.8-flash"
PRICE_IN, PRICE_OUT = 0.75, 3.75  # USD / 1M tokens, ref/pricing.md (through 2026-12-31)
PROMPT_DIR = ROOT / "review/v2"
TEXT_FILES = ["paper_text.txt", "refs_cited.csv", "changes_round1.md"]
IMAGES = ["fig3_cue_weights.png", "fig4_category_boundaries.png", "fig8_measurement_validity.png"]
KST = dt.timezone(dt.timedelta(hours=9))


def key():
    for line in (Path.home() / ".config/stt-exp/keys.env").read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("GEMINI_API_KEY_STTEXP="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("key not found")


def call(body):
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key()})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.load(r)
    return resp, time.time() - t0


def build_review(d: Path):
    prompt = (PROMPT_DIR / "phase9r2_phon_prompt.md").read_text(encoding="utf-8")
    parts = [{"text": prompt}]
    for f in TEXT_FILES:
        parts.append({"text": f"\n===== FILE: {f} =====\n" + (d / f).read_text(encoding="utf-8")})
    for f in IMAGES:
        parts.append({"text": f"\n===== IMAGE: {f} ====="})
        parts.append({"inline_data": {"mime_type": "image/png",
                                      "data": base64.b64encode((d / f).read_bytes()).decode()}})
    return parts


def main():
    mode = sys.argv[1]
    if mode == "canary":
        out = Path(sys.argv[2])
        parts = [{"text": (PROMPT_DIR / "phase9_canary_prompt.md").read_text(encoding="utf-8")}]
        level = "low"
    elif mode == "review":
        d, out = Path(sys.argv[2]), Path(sys.argv[3])
        parts = build_review(d)
        level = "high"
    else:
        raise SystemExit(__doc__)
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": level}, "maxOutputTokens": 65536}}
    ts = dt.datetime.now(KST).isoformat(timespec="milliseconds")
    resp, secs = call(body)
    u = resp.get("usageMetadata", {})
    tin = u.get("promptTokenCount", 0)
    tout = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
    cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
    text = "".join(p.get("text", "") for c in resp.get("candidates", [])
                   for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
    call_id = f"gem-{uuid.uuid4().hex}"
    rec = {"ts": ts, "call_id": call_id, "mode": mode, "model_requested": MODEL,
           "modelVersion": resp.get("modelVersion"), "thinkingLevel": level, "seconds": round(secs, 1),
           "usageMetadata": u, "cost_usd": cost, "finishReason": [c.get("finishReason") for c in resp.get("candidates", [])],
           "result": text, "request_body": body, "response": resp}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    log = ROOT / "results/v2/llm_logs/phase9r2_phon.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in rec.items() if k != "response"}, ensure_ascii=False) + "\n")
    with (ROOT / "results/v2/costs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": ts, "provider": "gemini", "model": MODEL, "cost_usd": cost, "n_calls": 1,
                            "note": f"turn 155 V9 2라운드 ② 음성학 검수자 {mode} (thinkingLevel {level}, "
                                    f"modelVersion {resp.get('modelVersion')}) call_id={call_id}",
                            "raw": f"review/v2/raw/phase9r2_phon_{mode}.json"}, ensure_ascii=False) + "\n")
    print(json.dumps({"cost_usd": round(cost, 4), "tokens_in": tin, "tokens_out": tout,
                      "modelVersion": resp.get("modelVersion"), "seconds": round(secs, 1),
                      "finish": rec["finishReason"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
