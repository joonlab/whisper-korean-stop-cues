# V2 사전등록 동결 해시 (V3, turn 113)

세 사전등록 파일은 **한 커밋**으로 동결했다(D-V3-1·D-V3-16). 동결 커밋에는 이 세 파일의 이름 바꾸기(`reports/prereg_drafts/*.draft.md` → `prereg/*.md`, 내용 변경 0, git 유사도 100%)만 들어 있다.

| 파일 | 커밋 해시(40자) | 커밋 시각(KST) | sha256 | 글자 수 |
|---|---|---|---|---|
| `prereg/v2_phase2_test.md` | f358ebc472aea1f30349b5a771fe2cb7b504247c | 2026-11-26 21:25:24 +0900 | 7160a706a7e787515c88b41e0ef7fe7d1a7a6c3605c5c091a3fa6b23bc632739 | 12,279 |
| `prereg/v2_phase3.md` | f358ebc472aea1f30349b5a771fe2cb7b504247c | 2026-11-26 21:25:24 +0900 | 3d95240871a73e1d58e6fec2ab42fb8c0d003edcf273ebdce8b1919ba59db017 | 12,332 |
| `prereg/v2_phase4.md` | f358ebc472aea1f30349b5a771fe2cb7b504247c | 2026-11-26 21:25:24 +0900 | 41ae746b7611200b96944f066e0558f0828ea7a0c5139c8cbec11901dce046d6 | 13,093 |

- 동결 시점 HEAD: f358ebc472aea1f30349b5a771fe2cb7b504247c (브랜치 `revision-phonetics`)
- 확인 명령: `git -C <루트> log -1 --format="%H %ci" -- prereg/<파일>.md`, `shasum -a 256 <루트>/prereg/<파일>.md`
- 동결 시점에 `results/v2/*/test/` 는 없었다(`find <루트>/results/v2 -type d -name test` 출력 없음). 사전등록이 가리키는 데이터·코드의 sha256 9건과 커밋 참조 15건은 실제 파일·git 과 일치했다(`results/v2/prereg_refs_check.json`, `scripts/v2/prereg_verify_refs.py`).
- 초안 이력: 초안은 `reports/prereg_drafts/` 에서 쓰고 고쳤다(커밋 9592ad8 → 40623df → e073d7b → 02e51b3 → 4505e2d). 동결 커밋의 부모가 4505e2d 다.

## 수정 규칙
- **이 커밋 이후 `prereg/` 의 세 파일은 다시 커밋하지 않는다.** 판정기가 각 파일의 마지막 커밋 해시를 이 표와 대조한다. 오탈자도 고치지 않는다.
- 수정은 `prereg/v2_amend_<n>.md` 새 파일로만 한다. 머리에 날짜·이유·바꾸는 원 문서와 절·그때까지 본 test 산출물 목록을 적는다. test 를 본 뒤의 수정은 «사후»로 표시한다. amend 파일의 해시는 이 파일 아래에 줄을 더해 적는다(위 표는 바꾸지 않는다).
- 문서와 코드가 다를 때는 정본 원칙(D-V3-13)을 따르고 `reports/prereg_deviations.md` 에 적는다.

## 원고용 문장
> The analysis plans were committed before any test-set evaluation (commit f358ebc472aea1f30349b5a771fe2cb7b504247c, 2026-11-26 21:25:24 +09:00). Test-set values seen before that commit (text-level error counts from the diagnostic phase) are listed in the registration's appendix.

## amend 기록
- 없음(동결 시점).
- turn 123 보충: amend_1~3 은 커밋 때 이 절에 줄을 더하지 않았다. git 기록(첫 커밋)으로 확인해 적는다.
  - `prereg/v2_amend_1.md`: 첫 커밋 e4a2af4 2026-11-26 21:59:53 +0900, 마지막 커밋 e4a2af4, sha256 8513a10b5956048ffd2710cf646dab8fc6192e59731a0dc5f85acd9183e135f4
  - `prereg/v2_amend_2.md`: 첫 커밋 9d6165f 2026-11-26 22:44:44 +0900, 마지막 커밋 9d6165f, sha256 c2cb280e6c2f36049bbf7824852906161e246f14928feb85571d11eacf1f227a
  - `prereg/v2_amend_3.md`: 첫 커밋 5caa706 2026-11-27 02:54:44 +0900, 마지막 커밋 5caa706, sha256 12dadb574c924944cf16523a269f749ff850a63c3c320aef59aed0732e021c36
  - `prereg/v2_amend_4.md`: 첫 커밋 0e60432 2026-11-28 07:49:39 +0900, 마지막 커밋 0e60432, sha256 9562c4bcdf48814e648a50ff6be35effd82eeaaa05b321b43be05e15697ba86b
  - amend_4 는 RQ4 test 산출물 0개에서 커밋했다(커밋 메시지에 확인 명령·결과).

## V7 사후 분석 계획 (사전등록 아님)
- `reports/phase5_plan.md`: 커밋 4840162f70ebc4334d62ea035391f76dbb177cf2 2026-11-29 22:17:28 +0900, sha256 08ce7939bdadf3b820a49ded95f4d26966996ee674e59e78b7eca7aaeb9a4e47. 옛 test 결과를 본 뒤 정의를 먼저 적고 값을 나중에 낸다는 것만 보증한다(D-V7-1). V7 의 post_hoc JSON 은 이 해시를 `plan_commit` 으로 단다.
