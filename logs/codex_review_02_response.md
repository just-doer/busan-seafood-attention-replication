# Codex 02단계 리뷰 응답

대상 리뷰: `logs/codex_review_02.md` (기준 커밋 `5d13397`) · 응답일: 2026-12-10 · 작성: Claude
연구자 지시: 높음·중간은 고침, 낮음은 고칠 수 있는 것은 고치고 안 고치는 것은 이유를 적음, `panel_species` 패널도 같은 원칙으로 다시 만듦 (main_set 판정은 2019–2022만).

재생성 순서: `python -m src.02_build.panel_price` → `python -m src.02_build.panel_species` → `python -m src.00_audit.exposure_shares` → `python -m src.02_build.panel_firm` → `python -m src.00_audit.wipan_coverage`.
재생성 결과(2019–2022 대조)는 `logs/data_audit.md` §11에 있다.

**검사 범위 (Codex 재검토 10.5 반영, 코드 기준으로 정정).** 사람이 보는 출력과 기록(실행 출력, `logs/`, `data_audit.md`)에서 2023 이후는 행 수와 키 중복만 낸다. 그러나 빌더 안의 저장 전 검사(통과하면 아무것도 출력하지 않고, 실패하면 멈추는 assert·예외)는 **전체 기간**에 걸린다:

| 모듈 | 전체 기간에 걸리는 저장 전 검사 |
|---|---|
| `wipan_read.py:46–49` | 위판일자 자리수·날짜 유효성 (실패 시 `ValueError`, 개수만 표시) |
| `wipan_tx.clean()` | 숫자 오류·빈 어종코드·중량·금액 ≤ 0 행 제외 (표본별 행 수만 로그) |
| `panel_price.py` | 키 중복, 빈 키, 병합 `validate`, 병합 뒤 행 수 |
| `panel_species.py` | 세 패널의 키 중복·키 결측·빈 키, 합산 패널 키 수, 병합 `validate` |
| `panel_firm.py` | 기업별 날짜 최솟값 ≥ 수집 시작일·최댓값 ≤ 표본 종료일·날짜 중복 (`:70–72`), 종가·지수 종가 결측·무한대·0 이하 (`:97–99`), 노출 비중표 매칭·비중 열 결측 (10.5 후속), 키 중복 |

실패 메시지는 개수나 종목코드만 담고 2023 이후 값·통계를 출력하지 않는다. 지금까지 모두 통과했다. 위 표의 값 검사를 잠금 해제 전까지 발견 구간에 한정할지는 연구자 결정 사항이다 (현재는 위 범위 그대로).

## 요약

| 항목 | 심각도 | 처리 | 바꾼 곳 |
|---|---|---|---|
| H1 확인 기간 메타데이터가 발견 기간 산출물에 들어오는 경로 | 높음 | 고침 | `src/02_build/wipan_tx.py` (새 공용 모듈), `panel_price.py`, `panel_species.py` |
| M1 빈 어종코드 3행 | 중간 | 고침 (제외, 개수 기록) | `wipan_tx.py`, `panel_price.py` |
| L1 날짜 형식 검사와 문자열 기간 비교 | 낮음 | 고침 | `wipan_read.py`, `wipan_tx.py` |
| L2 `pct_change` 전방 채움 | 낮음 | 고침 | `panel_firm.py` |
| L3 노출 비중 미리 반올림 | 낮음 | 고침 | `src/00_audit/exposure_shares.py` |
| L4 집계 대조에서 결측이 0이 됨 | 낮음 | 고침 | `panel_price.py` `agg_check`, `panel_species.py` 대조 |
| L5 행 수 로그 이름·시점 | 낮음 | 고침 | `wipan_tx.py`, 빌드 로그 두 개 |
| L6 음수·0원 거래 처리 근거 | 낮음 | 기록·추적은 고침. 처리 기준은 연구자 결정으로 넘겼고, 뒤에 '단가 계산에서 제외'로 결정·반영 (open_issues #18) | `wipan_tx.py`, `logs/open_issues.md` |
| 8절-3 병합 키 유일성·매칭 검사 | (후속 기준) | 고침 | `panel_price.py`, `panel_species.py`, `panel_firm.py` |
| 4절 거래량 0 행 보존 규칙 문서화 | (제안) | 고침 | `docs/data_dictionary.md` |
| 4절 표본 기간 경계 검사 | (제안) | 고침 | `panel_firm.py` |

## 항목별

### H1. 코드표는 2019–2022로만 만들고, 2023 이후 새 코드는 분리

- 거래 행 정리와 코드표 함수를 공용 모듈 `src/02_build/wipan_tx.py`로 모았다. 두 빌더가 같은 규칙을 쓴다.
- `codebook()`은 2019–2022 거래 행으로만 코드별 이름(여럿이면 `|`), 이름 개수, 최빈 이름을 만든다. 가격 패널의 `market_name`·`union_name`·`species_name`·`*_n_names`와 어종 패널의 `species_name`·`state_name`이 이 코드표에서 온다.
- 2023 이후 행에는 같은 코드표를 적용만 한다. 코드표에 없는 코드는 패널에서 이름을 비우고, 코드와 그 기간 이름을 `data/interim/confirm_new_codes_price.csv`(25행), `data/interim/confirm_new_codes_species.csv`(22행)로 뺐다. 목록 내용은 출력하지 않았다 (행 수만).
- 부산 지역 표시는 **거래 시점의 산지조합코드**로 판정한다. 가격 패널은 (날짜, 위판장, 어종, 산지조합코드, 어종상태)로 먼저 합산하고, 키별 조합코드(여럿이면 `|`)에 규칙을 적용한다. 위판장 단위로 전 기간 조합코드를 합치는 경로는 없앴다. 업종별 수협 근거 문구는 2019–2022 조합명으로만 판정하고, 코드표에 없는 조합코드는 "산지조합 374·355 아님 (2019–2022 코드표에 없는 조합코드)".
- `busan_region_markets.csv`는 2019–2022 거래의 (위판장, 조합코드) 쌍과 2019–2022 코드표로만 만든다.
- 확인 (2019–2022): 이름 없는 키 0, 조합코드가 둘 이상인 키 0, 부산 Y 위판장 9곳으로 이전과 같음.
- 어종 패널 `panel_species`도 같은 모듈로 다시 만들었다. main_set 판정은 원래대로 2019–2022 행만 쓰며, 결과 116개는 리뷰 반영 전과 같은 목록이다.

### M1. 빈 어종코드 행 제외

- `wipan_tx.clean()`에서 수산물표준코드가 빈 거래 행을 뺀다. 개수는 표본별로 빌드 로그(`rows_empty_species_disc`, `rows_empty_species_conf`)에 남긴다: 2019–2022 3행, 2023 이후 8행 (행 수만 확인).
- 저장 전 키 열(`market_code`, `species_code`)에 빈 문자열이 없는지 검사한다 (`panel_price.py`, 위반이면 멈춤).
- 2019–2022 코드 형식(어종 영숫자 6자리, 위판장 숫자 6자리, 조합 숫자 3자리) 오류 개수도 기록한다: 모두 0.
- 결과: 가격 패널 2019–2022 2,242,375행 (−3), 어종×어종상태 조합 806개 (−1).

### L1. 날짜 자리수 검사

- `wipan_read.read_csv_bytes()`가 `위판일자`를 `\d{4}-\d{2}-\d{2}`로 자리수까지 검사한다. 어긋나면 멈춘다.
- 빌더의 기간 비교는 파싱한 날짜(`Timestamp`)로 한다 (`wipan_tx.clean()`, 두 대조 함수). 빌더에는 문자열 날짜 비교가 남아 있지 않다. 남겨 둔 곳: `wipan_read.iter_months(until=...)`의 파일 이름(`YYYYMMDD`) 비교(파일 고르기용, 고정 자리수)와 점검 스크립트 `src/00_audit/wipan_market_check.py`·`wipan_state_check.py`의 `위판일자` 문자열 비교. 점검 스크립트는 빌더가 아니고, 위 자리수 검사로 문자열 비교가 날짜 순서와 같아지므로 고치지 않았다.

### L2. 수익률 결측 전방 채움

- 종목 `ret`과 지수 `mkt_ret` 모두 `pct_change(fill_method=None)`.
- 저장 전 `close`, `mkt_close`가 결측·무한대·0 이하가 아닌지 검사한다 (위반이면 멈춤). 현재 자료는 통과했고 수익률 값은 바뀌지 않았다.

### L3. 노출 비중 정밀도

- `exposure_shares_fy2021.csv`, `exposure_shares_fy2021_reported.csv`를 반올림 없이 저장한다. 화면 표시만 반올림한다.
- 확인: 기업별 주분석 비중 합 100.0%. 이전 저장값과의 최대 차이 0.048%p, 소수 첫째 자리로 반올림하면 `logs/data_audit.md` §7 표와 모두 같다. `panel_firm`은 새 값으로 다시 만들었다.

### L4. 집계 대조의 결측

- 집계 파일(15102794)에서 숫자로 못 바꾼 값이 있는 키는 값을 결측으로 두고 `bad` 표시를 붙인다. 대조 결과에 `both_agg_parse_fail`(1키: 2021-02-05/332004/810303)과 `both_comparable`(2,242,374키)을 따로 낸다. 비교 가능 키의 중량·금액은 모두 일치했다 (이 응답 시점, 음수·0원 거래 제외 전). 현재: 제외 거래가 있던 2키만 다르고, 제외 행을 되돌려 더하면 모두 일치 (L6 후속, `data_audit.md` §12).
- `panel_species`의 날짜×어종×어종상태 대조도 같은 방식으로 바꿨다.
- 참고: 집계 파일에만 있는 키 3개는 집계 파일 쪽 빈 어종코드 키다 (일별 쪽에서 M1로 제외).

### L5. 단계별 행 수 기록

- 빌드 로그(`data/interim/panel_price_build_log.csv`, `panel_species_build_log.csv`) 열: `rows_raw`, `rows_in_period_{disc,conf}`(기간 필터 직후), `rows_bad_num_{disc,conf}`, `rows_empty_species_{disc,conf}`, `rows_kept_{disc,conf}`, 집계 행 수(`rows_key_union_state` / `rows_key_market_region`). 최종 키 행 수는 실행 출력과 `logs/data_audit.md` §11.
- 2019–2022: 기간 안 32,883,077 → 숫자 오류 −1 → 빈 어종코드 −3 → 32,883,073 = 최종 패널 `n_tx_total` 합 (이 응답 시점). 현재: 중량·금액 ≤ 0 −3 (`rows_nonpos_*`) → 32,883,070 (L6 후속).

### L6. 음수·0원 거래

- **고친 것**: 2019–2022 예외 거래 개수를 빌드 로그(`disc_neg_kg_or_sales` 1, `disc_zero_sales_pos_kg` 2, `disc_zero_kg` 0)와 실행 출력에 남긴다.
- **고치지 않은 것과 이유**: 유지·제외·상계 중 무엇으로 할지는 정하지 않았다. 포털 메타데이터에 음수(정정·취소) 거래와 0원 거래의 의미가 없어, 정하면 추측이 된다 (CLAUDE.md 규칙 5). 지금은 이전과 같이 합산한다 (해당 두 키의 합계는 양수로 남음). 연구자 결정으로 넘겼다: `logs/open_issues.md` #18.
- **후속 (2026-12-10 연구자 결정, #18)**: 중량 ≤ 0 또는 금액 ≤ 0 거래 행은 단가 계산에서 빼기로 했다. `wipan_tx.clean()`이 이 행을 빼고 제외 개수(`rows_nonpos_disc` 3 / `rows_nonpos_conf` 0)와 2019–2022 내역(`disc_nonpos_*`)을 빌드 로그에 남긴다. 2019–2022 남은 행은 32,883,070. 위 열 이름 `disc_neg_kg_or_sales` 등은 `disc_nonpos_*`로 바뀌었다. 자세한 대조는 `logs/data_audit.md` §12.

### 8절-3. 병합 키 검사

- `panel_price`: 코드표·조합 표시 병합에 `validate="many_to_one"`/`"one_to_one"`, 병합 뒤 행 수 보존 검사, 집계 대조 병합 `one_to_one`.
- `panel_species`: main_set 병합 `many_to_one`, 집계 대조 `one_to_one`.
- `panel_firm`: 지수·노출 비중 병합 `many_to_one`, 두 노출 비중 파일 병합 `one_to_one`. 미매칭 건수 출력은 그대로 둔다 (2019–2022 0건).
- **후속 (Codex 재검토 10.5)**: `panel_firm`이 저장 전에 ① 표본 기업이 두 비중표에 모두 있는지 ② 비중표 종목코드 중복 ③ 패널의 비중 10개 열 결측을 검사하고, 어긋나면 멈춘다. 합성 입력(공시 총계 비중표에서 기업 1개 삭제)으로 멈추는 것을 확인했다. 실제 자료는 통과 (18,807행).

### 4절 제안

- 거래량 0 행 보존 규칙을 자료 사전 `zero_volume` 설명에 적었다.
- `panel_firm`이 종목별로 날짜가 수집 시작일 이상·`sample_end` 이하이고 날짜 중복이 없는지 검사한다 (위반이면 멈춤). 행을 조용히 걸러내지 않고 멈추게 했다.

## 리뷰 1절의 조회 범위 초과 기록

리뷰어가 `firm_sample.csv` 전체를 읽으면서 2023 이후 날짜(`first_trade`, `last_trade`, `listed`, `delisted`)가 출력됐다고 스스로 기록했다. 날짜 메타데이터이고 분석에 쓰이지 않았으며, 따로 조치하지 않는다.

## 이 응답 작업에서 하지 않은 것

- 어종상태 코드 불일치(open_issues #17)는 이번 리뷰 범위가 아니어서 그대로다.
- `src/06_confirm/`, 확인 표본 해시(`logs/confirm_hash.txt`)는 04 단계 일이라 손대지 않았다.
