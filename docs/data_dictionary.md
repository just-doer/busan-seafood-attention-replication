# 데이터 사전 (02_build 산출)

작성: 2026-12-10 · 재생성: `python -m src.02_build.panel_price`, `python -m src.02_build.panel_firm`, `python -m src.02_build.panel_species`

공통
- 기간: 2019-01-01 ~ 2025-12-31 (`config.yaml` `period`).
- `sample`: `discovery` (2019-01-01 ~ 2022-12-31) / `confirm` (2023-01-01 ~). **확인 표본(`confirm`) 행은 `docs/hypotheses_H4plus.md` 커밋 전까지 분석·시각화·기술통계에 쓰지 않는다** (CLAUDE.md 절대 규칙 1). 04_split 단계에서 해시로 잠근다.
- 날짜는 `datetime64[ns]` (시각 없음).

## 1. 가격 패널 `data/final/panel_price.parquet`

키: `date` × `market_code` × `species_code` (중복 없음). 거래가 있었던 날·위판장·어종 조합만 행이 있다 (거래 없는 날을 0으로 채우지 않음).

원천: 해양수산부 **일자별 위탁판매현황** (data.go.kr 15102791, 거래 단위, 포털 파일데이터 `data/raw/wipan/15102791/`). 거래 행의 `위판중량`(kg)·`위판금액`(원)을 키별로 합산한다. 위판장별어종별집계(15102794)는 2019–2022 대조에만 쓴다. 중량이나 금액이 숫자가 아닌 거래 행(예: 2021-02-05 해남군수협 화산지점 돌김, 위판중량 `########`)은 합산에서 뺀다. 2023 이후 일별 파일 일부는 값이 작은따옴표로 감싸져 있어 읽을 때 벗긴다. **수산물표준코드가 빈 거래 행도 뺀다** (2019–2022 3행, 304001 위판장; Codex 리뷰 M1). **중량 ≤ 0 또는 금액 ≤ 0 인 거래 행은 단가 계산에서 뺀다** (2026-12-10 연구자 결정, open_issues #18; 2019–2022 3행: 음수 1, 중량>0·금액 0원 2). 단가 = 금액 합 ÷ 중량 합이므로 이 행은 패널의 중량·금액·거래 수 합에서도 빠진다. 그래서 집계 파일 대조에서 이 행이 있던 키는 값이 다르고, 제외 행을 되돌려 더하면 같다. 2019–2022 제외 행은 `data/interim/nonpositive_tx_2019_2022.csv`. 거래 행 정리 규칙은 `src/02_build/wipan_tx.py`, 파일별 단계 행 수(기간 안, 숫자 오류 제외, 빈 어종코드 제외, 중량·금액 ≤ 0 제외 `rows_nonpos_*`, 남은 행)는 `data/interim/panel_price_build_log.csv`.

**코드표는 2019–2022 자료로만 만든다** (Codex 리뷰 H1): `market_name`·`union_name`·`species_name`·`*_n_names`는 2019–2022 거래 행의 이름이다. 2023 이후 행은 같은 코드표를 적용만 한다. 2019–2022 코드표에 없는 코드(2023 이후 새 코드)는 이름 열이 비어 있고, 코드와 그 기간 이름은 `data/interim/confirm_new_codes_price.csv`에 따로 둔다.

| 열 | 형식 | 내용 | 원자료 열 |
|---|---|---|---|
| `date` | date | 위판일자 | 위판일자 |
| `market_code` | str(6) | 위판장코드 | 위판장코드 |
| `species_code` | str(6) | 수산물표준코드 (영숫자 6자리) | 수산물표준코드 |
| `sample` | str | `discovery` / `confirm` | — |
| `market_name` | str | 위판장명 (2019–2022 코드표). 한 코드에 이름이 여럿이면 `\|`로 이어 붙임. 코드표에 없으면 빈 값 | 위판장명 |
| `union_code` | str | 그 날 그 위판장·어종 거래 행의 산지조합코드 (거래 시점 값, 여럿이면 `\|`) | 산지조합코드 |
| `union_name` | str | `union_code`의 2019–2022 코드표 이름. 코드표에 없는 조합코드가 있으면 빈 값 | 산지조합명 |
| `is_busan_region` | str | 부산 지역 위판장 표시: `Y` / `N` (산지조합코드 규칙, 아래) | 산지조합코드 |
| `busan_region_basis` | str | 위 표시의 근거 | — |
| `species_name` | str | 수산물표준코드명 (2019–2022 코드표, 여럿이면 `\|`). 코드표에 없으면 빈 값 | 수산물표준코드명 |
| `kg_total` | float | 위판중량 합 (kg), 모든 어종상태 | 위판중량 |
| `sales_total` | float | 위판금액 합 (원), 모든 어종상태 | 위판금액 |
| `n_tx_total` | int | 거래 행 수 | — |
| `price_kg_total` | float | `sales_total / kg_total` (원/kg). `kg_total ≤ 0`이면 결측 | — |
| `kg_{g}`, `sales_{g}`, `price_kg_{g}` | float | 어종상태 묶음 `g`별 중량·금액·kg당 가격. 그 상태 거래가 없으면 결측 | 어종상태코드 |
| `market_code_n_names`, `species_code_n_names` | float | 코드별 이름 개수, 2019–2022 기준 (1이 정상). 코드표에 없으면 빈 값 | — |

어종상태 묶음 `g`: `live` = 10 활어, `fresh` = 20 선어, `frozen` = 30 냉동, `other` = 그 밖 (40 건어, 50 가공, 99 없음 등).

**주 분석 범위는 전국 수협 위판장이다** (2026-12-10 연구자 결정, open_issues #14). 부산공동어시장은 15102791·15102794 자료(2019–2022)에 없어 플래그가 없다.

`is_busan_region` 규칙 (2026-12-10 연구자 확정, `src/02_build/wipan_tx.py` `busan_basis`): **산지조합코드로만** 정하고, **거래 시점의 산지조합코드**(그 행의 `union_code`)로 판정한다 (Codex 리뷰 H1: 위판장 단위로 전 기간 조합코드를 합치지 않음).
- 산지조합 374 부산시수산업협동조합, 355 기장수산업협동조합 소속 위판장 → `Y`
- 업종별 수협(근해통발·멸치권현망·제1/2구잠수기·제3.4구잠수기) 위판장 → `N`, 근거 "업종별 수협, 위판 장소 확인 불가" (업종별 판정은 2019–2022 조합명으로만)
- 그 밖 → `N`
- 2023 이후 행도 같은 조합코드 규칙을 적용한다. 2019–2022 코드표에 없는 조합코드는 근거 "산지조합 374·355 아님 (2019–2022 코드표에 없는 조합코드)". `확인필요` 값은 없다.

위판장별 표시 목록: `data/interim/busan_region_markets.csv` (2019–2022 거래 행으로만 만듦).

## 2. 기업 패널 `data/final/panel_firm.parquet`

키: `date` × `stock_code` (중복 없음). 종목별 거래일만 행이 있다. 표본 11개사 (`data/interim/firm_sample.csv` `include=True`). 동원F&B는 마지막 거래일 2025-07-30까지.

| 열 | 형식 | 내용 | 출처 |
|---|---|---|---|
| `date` | date | 거래일 | pykrx |
| `stock_code` | str(6) | 종목코드 | KRX |
| `sample` | str | `discovery` / `confirm` | — |
| `corp_code` | str(8) | DART 고유번호 | OpenDART |
| `name` | str | 회사명 | KIND |
| `market` | str | `유가` / `코스닥` | KIND |
| `mkt_index` | str | 시장모형 지수: 유가→`KOSPI`, 코스닥→`KOSDAQ` | — |
| `is_holding` | bool | 지주회사 (동원산업). 주분석 포함 + 제외 분석 | 연구자 결정 |
| `sample_end` | date | 표본 끝 (동원F&B 2025-07-31, 그 밖 2025-12-31) | config |
| `open`, `high`, `low`, `close` | float | 수정주가 (원) | pykrx `get_market_ohlcv(adjusted=True)` |
| `volume` | int | 거래량 (주) | pykrx |
| `zero_volume` | bool | 거래량 0인 날. 이런 날도 행을 지우지 않고 남긴다 (시가·고가·저가·거래량 0, 종가는 직전 값, 수익률 0) | — |
| `ret` | float | 수정 종가 일별 단순수익률 (`pct_change(fill_method=None)`, 결측을 앞 값으로 채우지 않음). 종목 첫 거래일은 결측. 저장 전 종가·지수 종가가 양수·유한값인지 검사 | — |
| `logret` | float | 로그 수익률 | — |
| `mkt_close` | float | 지수 종가 | FinanceDataReader KS11 / KQ11 |
| `mkt_ret` | float | 지수 일별 단순수익률 | — |
| `sh_distant` | float | FY2021 매출 중 원양 비중 (0–1) | `inputs/product_species_map_final.csv` + 사업보고서 |
| `sh_coastal` | float | 연근해양식 비중 | 〃 |
| `sh_surimi` | float | 가공_연육 비중 | 〃 |
| `sh_proc_other` | float | 가공_기타 비중 | 〃 |
| `sh_excl` | float | 제외(비수산·서비스) 비중 | 〃 |
| `sh_*_rep` | float | 같은 비중, 공시 총계 분모 (강건성용. 사조대림·사조산업은 합이 1을 넘음) | 〃 |

노출 비중 분모(주분석): 품목 행 금액의 단순합 (내부거래·연결조정 차감 전). FY2021 값 하나로 고정 (확인 기간 이전 측정).

## 3. 관심 지표 `data/interim/naver/`

| 파일 | 내용 |
|---|---|
| `search_main_{discovery,full}.parquet` | **주 관심 지표** '처리수관심' (오염수·처리수·수산물 방사능을 한 주제어로 묶은 네이버 데이터랩 조회). 열 `group, date, ratio, series, window, source_file` |
| `search_words_{discovery,full}.parquet` | 보조 지표: 단어별 세 그룹 (한 조회에서 함께 정규화) |

`ratio`: 조회 기간 안 최댓값 = 100인 상대지수. `discovery` 파일은 2019–2022 단독 정규화, `full` 파일은 2019–2025 정규화로 척도가 다르다. 발견 단계는 `discovery` 파일만 쓴다. 두 패널과는 `date`로 결합한다 (03_attention 단계). 결합본은 §8 `data/final/attention_daily.parquet`.

## 4. 분석 단위 결정 (2026-12-10 연구자, `config.yaml` `analysis_unit`, open_issues #16)

- **주 분석 패널**: 일 × 어종 × 어종상태, **전국 합산** → `data/final/panel_species_daily.parquet`
- **부산 비교 패널**: 주 × 어종 × 어종상태 × 지역(`is_busan_region` Y/N) → `data/final/panel_species_weekly_region.parquet`
- **강건성 합산 패널**: 일 × 어종, 어종상태를 합친 전국 합산 → `data/final/panel_species_daily_pooled.parquet` (2026-12-10 연구자 결정, open_issues #17)
- **단가** = 위판금액(집계 파일 이름으로 총 판매액) 합 ÷ 위판중량(물량, kg) 합. 두 합이 모두 0보다 클 때만 정의. 단가가 정의되는 날을 '거래 있는 날'로 센다.
- **main_set**: 2019–2022 달력일 1,461일 중 거래 없는 날 비율이 **10% 이하**(`main_set_max_missing: 0.10`)인 어종×어종상태 → `Y`, 나머지 `N`. 판정은 2019–2022 행으로만 한다. 2019–2022에 거래가 없는 조합은 `N`. 선정 목록: `data/interim/species_state_main_set_2019_2022.csv`.
- 원천·거래 행 정리는 가격 패널과 같다 (`src/02_build/wipan_tx.py`: 숫자 아닌 중량·금액 행, 빈 어종코드 행, 중량·금액 ≤ 0 행 제외). 모듈: `src/02_build/panel_species.py`. 단계별 행 수는 `data/interim/panel_species_build_log.csv`.
- 코드표(어종명·어종상태명)는 2019–2022 자료로만 만든다. 2023 이후에만 나오는 어종·어종상태 코드는 이름이 비어 있고 `data/interim/confirm_new_codes_species.csv`에 따로 둔다.
- **어종상태코드 (open_issues #17, 2026-12-10 연구자 확정)**: **일별 파일(15102791)의 어종상태코드를 기준으로 쓴다** (다시 매핑하지 않음). 집계 파일(15102794)은 대조용으로만 쓴다. 참고: 일별 파일은 같은 어종상태코드에 여러 어종상태명이 붙어 있고, 집계 파일과 코드 배분이 금액의 5.8%에서 다르다. 이 차이에 대한 강건성 점검용으로 어종상태를 합친 패널(§7)을 둔다. main_set 판정(§4)은 그대로다.

## 5. 어종 일별 패널 `data/final/panel_species_daily.parquet`

키: `date` × `species_code` × `state_code` (중복 없음). 거래가 있었던 조합만 행이 있다 (거래 없는 날을 채우지 않음).

| 열 | 형식 | 내용 |
|---|---|---|
| `date` | date | 위판일자 |
| `species_code` | str(6) | 수산물표준코드 |
| `state_code` | str | 어종상태코드 (일별 파일 값 그대로: 10, 20, 30, 40, 50, 99) |
| `sample` | str | `discovery` / `confirm` |
| `species_name` | str | 수산물표준코드명 (2019–2022 코드표). 2019–2022에 없는 코드는 빈 값 (`data/interim/confirm_new_codes_species.csv`) |
| `state_name` | str | 2019–2022 일별 파일에서 그 코드에 가장 많이 붙은 어종상태명 (10 (활), 20 (냉장/신선), 30 (냉동), 40 (건), 50 빈 값, 99 (활)). 2019–2022에 없는 코드는 빈 값 |
| `main_set` | str | `Y` / `N` (§4 규칙) |
| `kg` | float | 위판중량 합 (kg), 전국 |
| `sales` | float | 위판금액 합 (원), 전국 |
| `n_tx` | int | 합산한 거래 행 수 |
| `n_markets` | int | 거래가 있었던 위판장 수 |
| `price_kg` | float | `sales / kg` (원/kg). 두 합이 0보다 클 때만 |
| `trade_days_disc` | float | 2019–2022 거래 있는 날 수 (그 어종×어종상태, 모든 행에 같은 값). 2019–2022에 없으면 빈 값 |
| `miss_rate_disc` | float | 1 − `trade_days_disc` / 1,461 |

## 6. 어종 주간 지역 패널 `data/final/panel_species_weekly_region.parquet`

키: `week_start` × `sample` × `species_code` × `state_code` × `is_busan_region` (중복 없음).

| 열 | 형식 | 내용 |
|---|---|---|
| `week_start` | date | 주 시작일 (월요일). 2019-01-01이 속한 첫 주는 2018-12-31 시작 (2019-01-01부터의 날만 들어감) |
| `sample` | str | `discovery` / `confirm`. 2022-12-26 주는 2022-12-31까지(`discovery`)와 2023-01-01(`confirm`) 두 행으로 나뉜다 |
| `species_code`, `state_code`, `species_name`, `state_name`, `main_set` | | 일별 패널과 같음 (`main_set`은 일별 패널 판정을 그대로 붙임) |
| `is_busan_region` | str | `Y` = 산지조합 374·355 소속 위판장 거래 합, `N` = 그 밖 전국 위판장 거래 합 (§1 규칙, 거래 행의 산지조합코드로 판정) |
| `kg`, `sales`, `n_tx` | | 주·지역 안 합 |
| `n_days` | int | 그 주·지역에서 거래가 있었던 날 수 |
| `n_markets` | int | 거래가 있었던 위판장 수 |
| `price_kg` | float | `sales / kg` (원/kg), 일별 패널과 같은 방식 |

## 7. 어종 일별 합산 패널 (강건성용) `data/final/panel_species_daily_pooled.parquet`

키: `date` × `species_code` (중복 없음). 어종상태를 구분하지 않고 §5 일별 패널을 날짜×어종으로 합친 것. 어종상태 코드 배분이 파일마다 다른 문제(open_issues #17)에 영향을 받지 않는다. 거래가 있었던 조합만 행이 있다.

| 열 | 형식 | 내용 |
|---|---|---|
| `date` | date | 위판일자 |
| `species_code` | str(6) | 수산물표준코드 |
| `sample` | str | `discovery` / `confirm` |
| `species_name` | str | §5와 같음 (2019–2022 코드표) |
| `n_main_set_states` | int | 그 어종의 어종상태 중 §4 main_set=Y인 개수 (0–2). 기존 2019–2022 판정을 옮긴 값이며 합산 패널용 새 판정은 하지 않는다 |
| `kg`, `sales`, `n_tx` | | 모든 어종상태 합 (전국) |
| `n_states` | int | 그날 거래가 있었던 어종상태 코드 수 |
| `n_markets` | int | 거래가 있었던 위판장 수 (어종상태를 합쳐 다시 셈) |
| `price_kg` | float | `sales / kg` (원/kg). 두 합이 0보다 클 때만 |

## 8. 관심 지표 일별 패널 (TASK_03, 2026-12-10)

### 8.1 빅카인즈 원자료 `data/raw/bigkinds/`

- 연구자가 빅카인즈 웹에서 받은 기사 목록 엑셀 `NewsResult_<시작>-<끝>.xlsx` 4개.
  - 2019–2020, 2021–2022, 2023, 2024–2025로 나뉜다. 2023년만 1년 단위다.
  - 파일당 다운로드 한도는 20,000건(`config.yaml` `attention.bigkinds.file_row_limit`)이다. 한도와 같은 건수의 파일은 없다.
- 검색어(`attention.bigkinds.query`): `(오염수 OR 처리수) AND (수산물 OR 해산물 OR 수산업 OR 어민)`.
- 쓰는 열은 `뉴스 식별자`(기사 ID, `언론사코드8자리.일시17자리`), `일자`(YYYYMMDD), `분석제외 여부`다.
  - 본문 등 나머지 열은 읽지 않는다.
- 파일별 기록은 `data/interim/bigkinds_files.csv`에 있다. 항목은 파일 이름 기간, SHA-256, 행 수, 한도 도달 여부, 실제 첫·마지막 기사 일자, 기간 밖 기사 수, 파일 안 ID 중복이다.
- 모듈: `src/03_attention/news_daily.py`.
  - 파일 기간이 연구 기간을 겹침·빈 구간 없이 이어야 한다.
  - 기사 일자가 파일 기간 안에 있어야 한다.
  - 기사 ID 형식이 맞아야 한다.
  - 하나라도 어긋나면 멈춘다.
- 같은 기사가 두 번 들어가면 `뉴스 식별자`로 지운다 (처음 것 유지). 일별 집계는 `일자`를 쓴다.
- `분석제외 여부`는 빅카인즈가 붙인 표시다 (`중복`, `예외`, `중복, 예외`).
  - **주 지표는 표시를 뺀 `n_news_analysis`다** (2026-12-10 연구자 결정, open_issues #19, `config.yaml` `attention.bigkinds.main_count`).
  - 표시 기사까지 센 `n_news`(전부)는 강건성 검정용 보조 열로 남긴다.

### 8.2 `data/final/attention_news_daily.parquet`

키: `date` (2019-01-01 ~ 2025-12-31 모든 달력일, 2,557행, 중복 없음).

| 열 | 형식 | 내용 |
|---|---|---|
| `date` | date | 기사 일자 (빅카인즈 `일자`) |
| `sample` | str | `discovery` (< 2023-01-01) / `confirm` |
| `n_news` | int | 강건성 검정용 보조: 그날 기사 수 (기사 ID 중복 제거, `분석제외 여부` 표시 기사 포함). 기사가 없는 날 0 |
| `n_news_analysis` | int | **주 지표**: `n_news` 중 `분석제외 여부`가 빈 기사 수. 없는 날 0 |

### 8.3 `data/final/attention_daily.parquet`

키: `date` (2,557행, 중복 없음). §8.2에 네이버 주 관심 지표 '처리수관심'(§3 `search_main_*`)을 `date`로 왼쪽 결합한다. 모듈: `src/03_attention/attention_daily.py`.

| 열 | 형식 | 내용 |
|---|---|---|
| `date`, `sample`, `n_news`, `n_news_analysis` | | §8.2와 같음 |
| `search_main_disc` | float | 네이버 `discovery` 파일 `ratio` (2019–2022 단독 정규화, 0–100). 2023 이후 비어 있음. **발견 단계는 이 열을 쓴다** |
| `search_main_full` | float | 네이버 `full` 파일 `ratio` (2019–2025 정규화). 2019–2022 값도 2023 이후 최댓값에 따라 척도가 정해지므로 확인 표본 잠금이 풀리기 전(04_split·H4+ 커밋 전)에는 쓰지 않는다 |
| `abn_news` | float | 뉴스 비정상 관심: `n_news_analysis`의 요일 효과 AR(7) 잔차 (아래). 첫 7일(2019-01-01~07) 결측 |
| `abn_search` | float | 검색 비정상 관심: 네이버 disc 척도 계열의 요일 효과 AR(7) 잔차. 첫 7일 결측 |

**비정상 관심** (`python -m src.03_attention.abnormal`, TASK_04 연구자 지시):

- 모형: y_t = c + Σ_{k=1..7} φ_k y_{t−k} + Σ 요일 더미(화–일, 월 기준) + e_t, OLS.
- 추정 기간: **2019–2022만** (2019-01-08 ~ 2022-12-31, N = 1,454).
- 적용: 고정 계수를 전 기간에 적용한다. 잔차 = y_t − ŷ_t이고, 시차는 실제 관측값을 쓴다. 2023 이후 다시 추정하지 않는다.
- 계수표: `data/interim/abnormal_attention_ar7_params.csv`.
- 검색 계열은 2019–2022에 `search_main_disc`를 쓴다.
  - 2023 이후는 `search_main_full`에 2019–2022의 Σ disc / Σ full 비율을 곱해 disc 척도로 바꾼 값을 쓴다 (2026-12-10 연구자 결정 '환산 후 적용').
  - 발견 구간 `abn_search`는 full 값을 쓰지 않는다. 환산 비율은 출력·저장하지 않는다.
- 실행 순서: `news_daily` → `attention_daily` → `abnormal` (뒤 둘은 `attention_daily.parquet`을 다시 쓴다).

## 9. 표본 분할과 공용 로더 (04_split, TASK_04)

`python -m src.04_split.split`이 `data/final/*.parquet` 7개를 각 패널의 `sample` 열로 나눈다.

| 폴더 | 내용 |
|---|---|
| `data/final/discovery/<이름>.parquet` | `sample == discovery` (2019–2022). 발견용 `attention_daily`에서는 `search_main_full`을 뺀다 |
| `data/final/confirm/<이름>.parquet` | `sample == confirm` (2023–2025). 내용은 열지 않는다 |
| `logs/confirm_hash.txt` | 확인용 파일 7개의 SHA-256·행 수 (git 관리). 다시 돌려 해시가 다르면 덮어쓰지 않고 멈춘다 (`--rehash`는 연구자 지시 때만) |

- 공용 로더 `src/loader.py`: `load("<패널 이름>", columns=...)`는 `data/final/discovery/`만 읽는다.
  - 읽은 뒤 `sample`이 모두 `discovery`이고 `date` < 2023-01-01인지 검사한다.
  - `data/final/confirm/` 파일은 `ConfirmLockedError`를 낸다.
  - 그 밖 경로(전 기간 파일 `data/final/*.parquet` 포함)는 `PermissionError`를 낸다.
  - `verify_confirm_hash()`는 확인용 파일 바이트의 해시만 `logs/confirm_hash.txt`와 비교한다.
- **05단계 코드는 공용 로더로만 데이터를 읽는다** (CLAUDE.md 규칙 1).
- 커밋 전 검사 `python -m src.00_audit.loader_guard`: `src/05_*`의 직접 parquet 읽기, `pyarrow`·`polars` 등 import, `data/final`·`confirm` 경로 문자열, `path("final")`, 로더 내부 경로 함수 사용을 찾으면 실패(종료 코드 1).
- 확인용 파일은 `logs/confirm_hash.txt`가 생긴 뒤 다시 쓰지 않는다 (`split`을 다시 돌려도 발견용만 다시 씀, `--rehash`는 연구자 지시 때만). parquet에는 만든 pyarrow 버전이 들어가 환경이 바뀌면 같은 내용도 해시가 달라지기 때문이다.
- 전 기간 파일 `data/final/*.parquet`은 빌더가 다시 만들 때 쓰므로 남겨 둔다.

## 10. 사건 날짜 `inputs/events.csv`

열: `event_id, date, event, source_issuer, source_title, source_url, source_date_text, checked_on, note`. 출처 페이지는 2026-12-10에 열어 날짜 문구를 확인했다.

| event_id | date | 사건 | 출처 |
|---|---|---|---|
| E1_decision | 2021-04-13 | 일본 정부 ALPS 처리수 해양 방류 결정 (기본방침) | 총리관저 회의 기록 |
| E2_iaea | 2023-07-04 | IAEA 종합(최종) 보고서 공표 | METI 보도자료 |
| E3_discharge | 2023-08-24 | 해양 방류 개시 (13:03) | METI 장관 담화 |

E1은 METI 2023-07-04 보도자료의 배경 문장에 14 April 2021로 적혀 있다. 결정 당일 회의 기록을 따라 04-13을 유지한다 (연구자 결정, open_issues #20).

## 11. 기업 특성 `data/final/firm_chars_fy2021.parquet` (발견용 폴더에만 복사)

기업당 1행, 11개사다. 출처는 OpenDART 단일회사 주요계정(`fnlttSinglAcnt.json`, `bsns_year=2021`, `reprt_code=11011`)이며 `python -m src.01_collect.dart_financials` → `python -m src.02_build.firm_chars`로 만든다. 원응답은 `data/raw/dart/financials/`에 있다.

| 열 | 내용 |
|---|---|
| `stock_code`, `name` | 종목 |
| `fs_div` | `CFS` 연결 (7곳) / `OFS` 별도 (연결 재무제표가 없는 4곳: 한성기업·사조오양·사조씨푸드·CJ씨푸드, open_issues #21) |
| `rcept_no` | 값을 가져온 보고서 접수번호 (모두 2022년 접수, 일부는 2022년 정정본) |
| `assets`, `liabilities`, `equity` | 자산·부채·자본총계 당기 금액 (원). 자산 = 부채 + 자본 검사 통과 |
| `log_assets` | ln(자산총계) |
| `debt_ratio` | 부채비율 (%) = 부채총계 / 자본총계 × 100 |

날짜가 없는 고정 표라 `04_split`이 발견용 폴더에만 복사하고, 확인용 해시 대상이 아니다. 05 단계에서 `load("firm_chars_fy2021")`로 읽어 기업 패널에 `stock_code`로 붙인다.

## 12. 발견 단계 산출물 `output/discovery/` (05_discover, TASK_05)

모든 입력은 `src/loader.py`(발견용 폴더)로만 읽는다. 표는 `T*.csv`, 그림은 `F*.png`/`.pdf`이고, 요약 JSON도 함께 저장한다. 설정은 `config.yaml` `discover`에 있다. 후보 패턴 정리는 `logs/h4_candidates.md`.

| 모듈 | 산출 |
|---|---|
| `src/05_discover/price_a.py` | T01 교차검증 성능(전체·관심 제외·셔플), T02 월별 성능, T02b 셔플 반복, T03 SHAP 주효과(셔플 비교), T04 관심 상호작용 상위, F01 의존도, F02 R² 대 셔플 |
| `src/05_discover/price_a_cf.py` | T05 causal forest ATE(실제·셔플), T06 조절변수 중요도, T07 조절변수 구간별 CATE, F03 |
| `src/05_discover/firm_b.py` | T08 시장모형 베타(2019–2020), T09 교차검증 성능, T10 SHAP 주효과, T11 관심×특성 상호작용, T12 관심×비중 회귀(날짜 군집 SE, 셔플 순열 p), T13 관심 주효과·관심×로그 자산 회귀, F04, F05 |

극단일 제외 강건성 (2026-12-10): 각 모듈을 `--exclude-e1`로 돌리면, 결과 날짜가 `config.yaml` `discover.exclude_e1_window`(2021-04-06 ~ 2021-04-20) 안인 행을 빼고 셔플은 창 밖 날짜끼리만 섞는다. 산출은 `output/discovery/excl_E1window/`에 같은 파일명으로 쓴다. `src/05_discover/compare_excl.py`가 원래 결과와 후보(P1–P7)별 지표를 나란히 놓아 `output/discovery/T14_exclusion_comparison.csv`(열: candidate, metric, original, excluded_2021_04_06_to_20)를 만든다. causal forest T07은 상위 3개 조절변수에 더해 vol_shock·abn_news_l1·month를 항상 계산한다.


## 13. 신뢰 신호 `inputs/trust_signals.csv` (TASK_06-0, open_issues #22)

모듈: `python -m src.06_confirm.trust_signals`. 저장된 원자료만 쓰려면 `--offline`을 붙인다. 원자료는 `data/raw/mof_press/{list,doc,files}/`, `data/raw/korea_kr/{list,view,files}/`이고 요청 기록은 `logs/api_calls.jsonl`이다. 수집·판정 규칙의 근거는 `logs/deviations.md` "신뢰 신호 자료"에 있다.

| 열 | 내용 |
|---|---|
| `date` | 발표일. 첨부 파일명 앞 6자리(YYMMDD) 기준이고, 이상하면 본문 'M월 D일 기준' 날짜를 쓴다 |
| `title`, `link` | 보도자료 제목·주소 (해수부 게시판 또는 정책브리핑) |
| `release_type` | `regular_briefing`(정례 브리핑, H3 주 지표) / `adhoc_release`(해역 조사 보도자료 3건, 보조) |
| `adhoc_release` | Y/N |
| `briefing_no` | 회차 (1–320, '일차' 표기 포함) |
| `contains_seafood_test` | Y/N: 수산물 방사능 검사 결과 문단이 있는지 (`SEAFOOD_TEST_RULE`) |
| `source` | `mof_board` / `korea_kr(기관)` / `missing` |
| `date_source`, `date_note` | `file_prefix` / `body_date` 와 그 근거 문장 |
| `board_date` | 게시판(또는 정책브리핑) 게시일 |
| `gap_days_prev` | 앞 회차와의 날짜 간격 |
| `test_text_source`, `body_hwpx_agree` | 판정에 쓴 글(게시판 본문, hwpx), 둘의 판정 일치 여부 |
| `attach_name`, `seafood_test_excerpt` | 받은 첨부 파일명, Y 판정 근거 문장 (160자) |

주간 전환일은 2024-05-22 (225차 공지, `config.yaml` `trust_signals.weekly_switch`)다.

## 14. 확인 단계 산출물 `output/confirm/` (06_confirm, TASK_06)

정의와 판정 규칙은 `logs/deviations.md`에 있고, 결과 요약은 `logs/results_log.md`에 있다. 확인 표본은 `load_confirm()`으로만 읽는다.

| 파일 | 내용 | 모듈 |
|---|---|---|
| T21_H1_price_fe | H1 패널 FE: 누적 효과(`sum_l0_l7`), 결합 Wald, 시차별 계수 | price |
| T22_H4_tost | H4: 누적·시차별 TOST, 90%·95% 구간, 최소 동등성 경계, `verdict_component` | price |
| T23_H3_price_trust_interaction | H3 가격: 주 모형과 보조 4개 (주간 기간만, 일일 기간 통제, S_{t−1}, 별도 발표 7일 창) | price |
| T25_event_study_portfolio_CAR | 사건연구 포트폴리오 CAR (주 검정)과 횡단면 t (보조) | firm |
| T26_event_study_firm_CAR, T26b_event_study_market_model | 기업별 CAR, 사건별 시장모형 ([−250, −30]) | firm |
| T27_market_model_2021_2022 | 일별 AR 패널용 시장모형 | firm |
| T28_firm_attention_main | 관심 주효과 (전체 `full`, 사건 창 밖 `outside_event_windows`), 날짜 군집·Holm·순열 p | firm |
| T29_firm_attention_x_share | 관심×유형별 매출 비중 4개 | firm |
| T30_H3_firm_trust_interaction | H3 기업: S(주 지표)·A7(별도 발표, 보조) × 관심 | firm |
| T31_H6_attention_x_logassets | 관심×표준화 로그 자산 (`primary_H6` = abn_news_cum7) | firm |
| T32_verdicts | 가설별 판정·주 통계·규칙 | verdicts |

## 15. 강건성 산출물 `output/robust/` (07_robust, TASK_07)

모두 보조 분석이고, 첫 열 `analysis_status`에 "사전등록 판정 불변"을 적었다. 결과 요약은 `logs/results_log.md`에 있다. 설정은 `config.yaml` `robust`에 있다.

| 파일 | 내용 | 모듈 |
|---|---|---|
| T40_winsor_H1_H4 | 기준(06 재계산)과 dlogp 1%/99% 윈저라이즈: H1(전체)·H4(사건 창 밖) 누적 효과, TOST, 90% 구간, 최소 동등성 경계 | price |
| T41_weekly_H1_H4 | 주간 전국 단가, 관심 이번 주·지난주 (`*_w0`, `*_w1`) | price |
| T42_busan_vs_other_weekly | 주간 지역 패널: 그 외 지역 누적(`other_regions_sum`), 부산 − 그 외(`busan_minus_other_sum`), 부산(`busan_sum`) | price |
| T43_pooled_H1_H4 | 어종상태 합산 일별 패널 | price |
| T44_nnews_all_price, T44_nnews_all_firm | 뉴스 관심 = n_news 기반 비정상 관심 (AR(7), 발견 표본 고정 계수) | price, firm |
| T45_placebo_frozen | 위약: 냉동 계열 (`series_list`) | price |
| T46_placebo_pseudo_events, T46b_pseudo_event_CAR_draws | 가짜 사건일 1,000개 포트폴리오 CAR 분포와 실제 CAR의 위치 | firm |
| T47_firm_sample_index | 기업 표본·지수 변경별 사건 CAR, H2b·H2c·H3·H5b·H6 (날짜 군집 p, 검정별 Holm(6)) | firm |
| T48_H3_by_briefing_regime_price, _firm | H3를 일일·주간 브리핑 기간으로 나눈 추정 | price, firm |
| T49_robust_summary | 점검별로 사전등록 규칙을 적용한 결론(`implied_result`)과 확인 단계 판정의 비교 | summary |

## 16. 논문용 표·그림 `output/paper/` (08_export, TASK_08)

모듈: `python -m src.08_export.paper`. 파일 목록과 출처는 `logs/results_log.md` "08_export"에 있다. 영문 제목·주석은 `output/paper/captions.md`에 있다. 표는 CSV(utf-8-sig)와 LaTeX(`booktabs`, `threeparttable`)로, 그림은 PNG(300 dpi)와 PDF로 쓴다. 영문 산출물에 한글이 남으면 코드가 멈춘다.

## 17. 탐색적 분석 산출물 `output/exploratory/` (09_exploratory, TASK_09)

모두 사전등록에 없던 탐색적 분석이며 판정표(H1–H6)를 바꾸지 않는다. 첫 열 `analysis_status`에 이를 적었다. 결과 요약은 `logs/results_log.md` "09_exploratory"에 있다.

| 파일 | 내용 | 모듈 |
|---|---|---|
| T50_volume_H1_H4 | 표본(`sample`)×모형(`spec`: 물량 주 명세는 vol_shock 없음, 물량 보조는 vol_shock 포함, 가격은 06 식)×검정(`test`: 전체 행 / 사건 창 밖)별 관심 누적 효과(Σβ, SE, p, 90% 구간), 모형 안 Holm(2), 참고용 TOST(±0.005), 종속변수 평균·SD | volume |
| T51_bound_rationale | dlogp 표준편차(전체, 계열 평균 제거, 계열별 SD 중앙값, 사건 창 밖)와 평균 \|dlogp\|, ±0.005가 그 값의 몇 %인지 (`bound_pct_of_measure`) | volume |
| T52_firm_mde | 검정력 80% 최소 검출 효과: 사건 CAR(포트폴리오, 두 사건 평균, 횡단면), 일별 AR 패널 계수(주효과, ×연근해양식, ×브리핑일, ×로그 자산). `alpha_rule`, `se`, `mde_80`, 관측값, 일별 AR SD 대비 비율 | power |
| T53_retail_series | KAMIS 소매 계열(품목×품종×등급×단위)별 표본(`sample`)별 기간, 조사일 수, 평균 조사 시장 수, 평균 가격, `price_unit`(원/kg 또는 원/1마리 등), 짝인 위판 계열(`auction_series`), 집합 표시(`set_matched`, `set_matched_fresh`), 로그 변화 SD | retail |
| T54_retail_vs_auction | 표본×시장(소매·위판)×집합×통제×검정(전체 행/사건 창 밖)별 관심 누적 효과(Σβ, SE, p, 90% 구간, TOST ±0.005, 최소 동등 경계), Holm(2), 종속변수 SD, ±0.005가 그 SD의 몇 %인지(`bound_pct_of_dep_sd`). SE를 낼 수 없는 행은 `tost_component`에 표시 | retail |

- KAMIS 소매 원자료: `data/raw/kamis/<품목코드>/<YYYYMM>.json` (공공데이터포털 15156065, `src.01_collect.kamis_retail`), 목록 `manifest.csv`. 전국 평균 일별 계열: `data/interim/kamis_retail_daily.csv` (열: 품목·품종·등급·단위 코드와 이름, date, price(그날 조사 시장 평균 환산가격), n_markets, series, price_unit, auction_series, set_matched, set_matched_fresh).
