#!/usr/bin/env python3
"""V4 ① (turn 114): FLEURS dev 226발화를 V2 넓힌 음소판 측정 코드 그대로 잰다 — prereg/v2_phase3.md §2.

«같은 코드»의 뜻: scripts/v2/phase2_measure.py 의 align()·spk_range()·measure_utt()·main() 을 import 해서 그대로 부른다.
바꾸는 것은 입력 목록과 캐시·출력 경로 세 가지뿐이다(phase2_measure.py·phase2_lib.py 는 고치지 않는다).
  - load_items : manifest 의 dataset=fleurs·split=dev 만. test 는 읽지 않는다(있으면 멈춤).
  - speaker    : FLEURS 는 화자 ID 가 없다 → «발화 하나를 한 화자로» (§2). speaker = "fleursutt:<발화 ID>".
                 그래서 spk_range() 의 Pitch floor·ceiling 이 발화마다 정해지고, MFA 도 발화마다 따로 적응한다.
  - hyp        : None (RQ3 는 Whisper 정오를 쓰지 않는다 → whisper_* 열 빈칸)
  - CACHE      : data/cache/v2_phase3_fleurs_dev/ (커밋 안 함), 출력 results/v2/phase3/fleurs_dev/
화자 z(30토큰 미만이면 None)는 발화마다 계산되지 않아 빈칸이 된다. RQ3 는 화자 z 를 쓰지 않는다(§2).
macOS spawn 자식도 이 모듈을 __mp_main__ 으로 다시 읽으므로 경로 바꾸기는 모듈 최상위에서 한다.

usage (연구 루트 절대경로):
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_fleurs_measure.py --align
  /usr/bin/python3 ~/.claude/skills/relay/scripts/relay_lock.py heavy -- <ROOT>/.venv/bin/python <ROOT>/scripts/v2/phase3_fleurs_measure.py
"""
import hashlib
import json
import os
import sys

os.environ["PHASE2_EXT"] = "1"          # 넓힌 음소판(--ext) — spawn 자식에도 전달
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase2_measure as M  # noqa: E402

ROOT = M.ROOT
LIB_SHA = "cad3a61c9e8eec341a7c4cbb30a46d5bf82f59aa995fd34ec76c0075d205ae62"   # prereg/v2_phase3.md §2
OUT_DIR = os.path.join(ROOT, "results", "v2", "phase3", "fleurs_dev")
M.CACHE = os.path.join(ROOT, "data", "cache", "v2_phase3_fleurs_dev")


def load_fleurs_dev():
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    items = [dict(id=d["id"], audio=d["audio"], ref=d["ref"], speaker=f"fleursutt:{d['id']}", split="dev",
                  sent_group=d["sent_group"], hyp=None)
             for d in man if d["dataset"] == "fleurs" and d["split"] == "dev"]
    assert all("/test/" not in d["audio"] for d in items), "FLEURS test 파일이 섞였다"
    return sorted(items, key=lambda d: d["id"])


M.load_items = load_fleurs_dev


def main():
    sha = hashlib.sha256(open(os.path.join(HERE, "phase2_lib.py"), "rb").read()).hexdigest()
    if sha != LIB_SHA:
        sys.exit(f"phase2_lib.py sha256 {sha[:12]} ≠ 사전등록 {LIB_SHA[:12]} — 멈춤")
    align = "--align" in sys.argv[1:]
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(M.CACHE, exist_ok=True)
    sys.argv = [os.path.join(HERE, "phase2_measure.py"), "--ext", "--out-dir", OUT_DIR] + (["--align"] if align else [])
    M.main()
    if align:
        return
    p = os.path.join(OUT_DIR, "measure_meta.json")
    meta = json.load(open(p, encoding="utf-8"))
    meta["inner_command"] = meta.get("command")
    meta["command"] = ".venv/bin/python scripts/v2/phase3_fleurs_measure.py  (정렬: 같은 스크립트 --align, 둘 다 relay_lock heavy 안)"
    meta["git_commit"] = M.L.git_commit()
    meta["phase2_lib_sha256"] = sha
    meta["dataset"] = "fleurs dev (manifest split=dev, 226발화)"
    meta["speaker_key"] = "발화 ID (prereg/v2_phase3.md §2 «발화 하나를 한 화자로»)"
    sg = {d["id"]: d["sent_group"] for d in load_fleurs_dev()}
    for u in meta.get("utts", []):
        u["sent_group"] = sg.get(u["utt"])
    json.dump(meta, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
