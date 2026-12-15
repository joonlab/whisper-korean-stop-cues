#!/usr/bin/env python3
"""V3 turn 110 (D-V3-3): RQ3 자극 원천의 개발/확증 분할. 화자 ID·문장 묶음 ID 목록만 쓴다(오디오·정답 텍스트·측정값을 읽지 않는다).

단위(층 셋, 층마다 따로 나눈다)
  zeroth_dev   : Zeroth dev 화자 20명 (manifest split=dev)
  zeroth_train : 겹침 제거 학습 풀 화자 82명 (results/v2/overlap/train_pool_ids.txt 의 화자 부분)
  fleurs_dev   : FLEURS dev 는 화자 ID 가 없어 문장 묶음(manifest sent_group) 단위 — 같은 문장이 두 쪽에 들어가지 않게
규칙: 층마다 단위 ID 를 정렬 → random.Random(SEED).shuffle → 앞 round(0.2·n) 개 = develop, 나머지 = confirm.
      섞은 순서 전체(ranked)를 함께 남긴다. 자극 후보가 develop 쪽에 모자랄 때 confirm 에서 develop 으로 옮기는 순서다
      (규칙은 prereg/v2_phase3.md, 옮기기는 Whisper 채점 전에만, develop → confirm 은 금지).
재현: ./.venv/bin/python scripts/v2/rq3_split.py
출력: results/v2/rq3_split/speaker_split.json
"""
import hashlib, json, os, random, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "v2", "rq3_split")
SEED = 20261126
DEV_SHARE = 0.2


def git_head():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def main():
    man = [json.loads(l) for l in open(os.path.join(ROOT, "data", "manifest.jsonl"), encoding="utf-8")]
    units = {
        "zeroth_dev": sorted({d["speaker"].split(":")[1] for d in man if d["dataset"] == "zeroth" and d["split"] == "dev"}),
        "zeroth_train": sorted({l.strip().split("_")[0] for l in open(os.path.join(ROOT, "results", "v2", "overlap", "train_pool_ids.txt")) if l.strip()}),
        "fleurs_dev": sorted({d["sent_group"] for d in man if d["dataset"] == "fleurs" and d["split"] == "dev"}),
    }
    test_spk = {d["speaker"].split(":")[1] for d in man if d["dataset"] == "zeroth" and d["split"] == "test"}
    assert not (set(units["zeroth_dev"]) | set(units["zeroth_train"])) & test_spk, "test 화자가 섞였다"
    fleurs_test_groups = {d["sent_group"] for d in man if d["dataset"] == "fleurs" and d["split"] == "test"}
    strata = {}
    for name, ids in units.items():
        ranked = list(ids)
        random.Random(f"{SEED}:{name}").shuffle(ranked)
        k = int(round(DEV_SHARE * len(ranked)))
        strata[name] = dict(unit="speaker" if name.startswith("zeroth") else "sent_group", n=len(ranked),
                            develop=sorted(ranked[:k]), confirm=sorted(ranked[k:]), ranked=ranked,
                            n_develop=k, n_confirm=len(ranked) - k)
    strata["fleurs_dev"]["sent_groups_also_in_fleurs_test"] = len(set(units["fleurs_dev"]) & fleurs_test_groups)
    body = json.dumps(strata, ensure_ascii=False, sort_keys=True)
    res = dict(command=".venv/bin/python scripts/v2/rq3_split.py", git_commit=git_head(), seed=SEED, develop_share=DEV_SHARE,
               shuffle_rule="층마다 정렬 뒤 random.Random(f'{seed}:{층 이름}').shuffle, 앞 round(0.2n) = develop",
               inputs=["data/manifest.jsonl (dataset·split·speaker·sent_group 열만)", "results/v2/overlap/train_pool_ids.txt"],
               finetuned_model_rule="미세조정 모델(V6)의 RQ3 분석에는 zeroth_train 층 자극을 쓰지 않는다(학습 풀 화자라 학습에 들어간 발화일 수 있음)",
               strata=strata, sha256_of_strata=hashlib.sha256(body.encode()).hexdigest())
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "speaker_split.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({k: (v["n_develop"], v["n_confirm"]) for k, v in strata.items()}, res["sha256_of_strata"][:16],
          "fleurs dev∩test 문장묶음", strata["fleurs_dev"]["sent_groups_also_in_fleurs_test"])


if __name__ == "__main__":
    main()
