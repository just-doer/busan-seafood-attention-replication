# Replication package

**Risk Attention, Auction Prices and Gross Receipts in Korean Seafood Markets**

This folder holds the code, inputs, design documents, logs and paper tables/figures for the study. It does not contain data files or API keys. All data come from public sources (Table 2 of the paper) and are downloaded again by the code or, where noted, by hand.

Project notes in `docs/` and `logs/` are written in Korean. Paper outputs in `output/paper/` are in English.

## Contents

| Path | Content |
|---|---|
| `src/` | All analysis code, one folder per stage (`00_audit` … `09_exploratory`), plus the post hoc revision analyses `src/09_revision/` (R1–R9) and `src/codex_revision/` (independent checks, lag exclusions `policy_lags.py`, gross-receipts decomposition `policy_accounting.py`, `policy_totals.py`, `policy_receipts.py`, and submission checks `policy_submission_checks.py`). Every step runs as `python -m src.<stage>.<module>` from this folder. |
| `src/loader.py` | Shared data loader. `load()` reads only `data/final/discovery/`. `load_confirm()` reads the confirmation files only after checking their SHA-256 against `logs/confirm_hash.txt`. |
| `config.yaml` | Periods, split date (2023-01-01), seed, file paths, model settings. |
| `inputs/` | Hand-checked input tables: event dates, product-to-exposure map (FY2021), government briefing list (trust signals). See `inputs/README.md`. |
| `docs/` | `research_design.md` (design, H1–H3), `hypotheses_H4plus.md` (preregistered H4–H6), `data_dictionary.md`. |
| `logs/` | `confirm_hash.txt` (confirmation-file hashes), `deviations.md` (clarifications before opening the confirmation sample; departures), `results_log.md`, `data_audit.md`, `open_issues.md` (decisions), `h4_candidates.md` (discovery patterns P1–P7), Codex review records, `api_calls.jsonl` (API call log, keys redacted). |
| `results/revision/` | Post hoc (not preregistered) revision analyses: tables R1a–R8d, Figures 2–3 (1200 dpi TIFF), `revision_summary.md`, `review2_facts.md`, `codex_check.md`, independent checks in `codex/`, and policy/submission outputs in `policy/` (including `table_b6_species_mix.csv` and `h4_additional_sensitivity.csv`). Confirmatory verdicts H1–H6 are unchanged. |
| `output/paper/` | Paper tables T1–T5 (CSV, LaTeX), figures F1–F3 (PNG, PDF), `captions.md`. |
| `LICENSE` | MIT License for the code. |
| `data/` | Empty folders (`raw`, `interim`, `final`). The code fills them. |

Not included: `data/` contents (raw downloads and built panels), `.env` (API keys), console run logs (`logs/run/`), and the stage outputs other than `output/paper/` (`output/discovery`, `output/confirm`, `output/robust`, `output/exploratory`), which the code regenerates.

## Preregistration and confirmation-file hashes

- Hypotheses H4–H6: `docs/hypotheses_H4plus.md`, commit `17dff1c14e84eb4b940f3fefa75d2a319028d86e` (2026-12-10 21:38:35 +0900). OSF: https://osf.io/6cg8k.
- Clarifications made before the confirmation sample was opened: `logs/deviations.md`, commit `b43ddd5` (2026-12-10 23:47:25 +0900).
- Confirmatory results: commit `cf7b079` (2026-12-10 23:49:59 +0900).
- Confirmation files (2023-01-01 to 2025-12-31), SHA-256 recorded by `src.04_split.split` on 2026-12-10 before any discovery analysis (`logs/confirm_hash.txt`, commit `427b4a9`):

| SHA-256 | Rows | File |
|---|---:|---|
| `52db1429de6d0d4d6cbed885d42828c565d29c2c169b74590c8207164beda94d` | 1,096 | `data/final/confirm/attention_daily.parquet` |
| `6f5e1e7629c5f94f3b7d762e34d28764b92a19eed8062a15bb468e6ee93c7ee9` | 1,096 | `data/final/confirm/attention_news_daily.parquet` |
| `38d8db0d2f23e53278d275d0b87f295a3be769c3679c42ef03ef013ae2d5202b` | 7,939 | `data/final/confirm/panel_firm.parquet` |
| `88817e3065657c1c113c812f037eb162e8d6b767b4f13ab11d14f84ee3889609` | 1,661,347 | `data/final/confirm/panel_price.parquet` |
| `4cfcb13b18a7b017beed429ce00c2830cd623a41af018381831bc89223a23b54` | 319,278 | `data/final/confirm/panel_species_daily.parquet` |
| `39f66c3d9a4bd83cc8f7e9653e05b10f04860a5932a35475b69256e79a97a81a` | 211,172 | `data/final/confirm/panel_species_daily_pooled.parquet` |
| `0f4a02f4939b1fea36a8495906f77f0cbefa3c30127ab97508de79c26eee8800` | 80,047 | `data/final/confirm/panel_species_weekly_region.parquet` |

A parquet file stores the pyarrow version that wrote it, so the hashes match only when the same raw downloads are processed in the pinned environment (`requirements-lock.txt`). Row counts are the easier check.

## Setup

1. Python 3.11. Create a virtual environment and install the pinned packages:
   `py -3.11 -m venv .venv` then `.venv\Scripts\python -m pip install -r requirements-lock.txt`
   (`requirements.txt` lists the top-level packages.)
2. Copy `.env.example` to `.env` and fill in your own keys: `DATA_GO_KR_KEY` (data.go.kr; the auction file service and, for the exploratory retail analysis, dataset 15156065 need an approved application) and `OPENDART_KEY` (OpenDART). The Naver keys are not needed (the search index is read from downloaded Excel files).
3. Files that must be downloaded by hand (the services offer no usable API for them):
   - Naver DataLab search trend, two Excel files for the topic group in `config.yaml` (`attention.naver_main_groups`): one for 2019-01-01 to 2022-12-31 and one for 2019-01-01 to 2025-12-31 → `data/raw/naver/`.
   - BigKinds news search results for the query in `config.yaml` (`attention.bigkinds.query`), split into periods under the 20,000-row export limit → `data/raw/bigkinds/NewsResult_<start>-<end>.xlsx`.

## Reproduction order

Run from this folder. Stages 01–04 build the data; 05 is the discovery stage; 06 is the preregistered confirmatory test.

| Step | Command | Output |
|---|---|---|
| Checks | `python -m src.00_audit.check_env` | Confirms `.env` keys are present (values are not printed) |
| 01 Collect | `python -m src.01_collect.fisheries --dataset all --source portal --sleep 8` | Daily (15102791) and aggregate (15102794) auction files → `data/raw/wipan/`, `data/raw/fisheries/` |
| | `python -m src.01_collect.firms` → `python -m src.01_collect.firm_sample` | Candidate firms and the 11-firm sample |
| | `python -m src.01_collect.stock_prices`, `python -m src.01_collect.market_index` | Adjusted prices; KOSPI/KOSDAQ |
| | `python -m src.01_collect.dart_financials`, `python -m src.01_collect.dart_sales` | FY2021 financials and product-line sales (OpenDART) |
| | `python -m src.01_collect.naver_datalab` | Reads the Naver Excel files |
| 02 Build | `python -m src.02_build.panel_price` → `panel_species` → `panel_firm` → `firm_chars` | Auction price panels, firm panel, firm characteristics |
| 03 Attention | `python -m src.03_attention.news_daily` → `attention_daily` → `abnormal` | Daily news counts, search index, abnormal attention (AR(7) fitted on 2019–2022) |
| 04 Split | `python -m src.04_split.split` | Discovery/confirmation files; checks hashes (see note below) |
| 05 Discovery | `python -m src.05_discover.price_a`, `price_a_cf`, `firm_b`, each also with `--exclude-e1`, then `python -m src.05_discover.compare_excl` | `output/discovery/` |
| 06 Confirm | `python -m src.06_confirm.trust_signals --offline` (needs `data/raw/mof_press`, `data/raw/korea_kr`; otherwise run without `--offline` to download, or use `inputs/trust_signals.csv` as committed) → `python -m src.06_confirm.price` → `firm` → `verdicts` | `output/confirm/T21–T32` |
| 06 Replication | `python -m src.06_confirm_codex` | Independent second implementation and comparison |
| 07 Robustness | `python -m src.07_robust.price` → `firm` → `summary` | `output/robust/` |
| 08 Paper | `python -m src.08_export.paper` | `output/paper/` |
| 09 Exploratory | `python -m src.09_exploratory.volume` → `power`; `python -m src.01_collect.kamis_retail` → `python -m src.09_exploratory.retail` | `output/exploratory/` (not preregistered) |
| 09 Revision (post hoc) | `python -m src.09_revision.r1_effect_units` → `r2_gov_stockpile` → `r3_level_gap` → `r3_placebo` → `r4_event_study` → `r4_placebo` → `r5_records` → `r6_facts` → `r7_h4_lags_firmfe_weights` → `r8_r3_rolling_control` → `r9_figures` | `results/revision/` (post hoc, not preregistered; confirmatory verdicts H1–H6 unchanged). `r2` downloads the press releases into `data/raw/mof_press/` and `data/raw/korea_kr/` (or reuses files already there); `r5` reads the git history of the original analysis repository, so in this copy it reports this repository's history instead; `r6` needs `output/exploratory/` from step 09 Exploratory |
| 09 Revision check | `python -m src.codex_revision` | Independent re-implementation of R1, R3, R4, R5 → `results/revision/codex/` |

Note on step 04. `logs/confirm_hash.txt` is included, so `split` treats the confirmation files as already fixed: it does not rewrite them and stops if they are missing or differ. On a fresh copy, run `python -m src.04_split.split --rehash` to write the confirmation files and record their hashes, then compare the new `logs/confirm_hash.txt` with the table above (keep a copy first). `load_confirm()` checks the hashes in that file before every read.

Audits used before every commit: `python -m src.00_audit.loader_guard` (stage 05–09 code must read data only through `src/loader.py`) and `python -m src.00_audit.secret_scan` (no `.env` key value in the folder or the git history).

## Seeds and determinism

The random seed is `seed` in `config.yaml`. Shuffles, permutations and model fits use it.

## Data sources

Ministry of Oceans and Fisheries daily consignment sales (data.go.kr 15102791, 15102794); Korea Exchange prices via pykrx and FinanceDataReader; OpenDART; BigKinds (Korea Press Foundation); Naver DataLab; Ministry of Oceans and Fisheries and Korea Policy Briefing (briefings); KAMIS retail prices (data.go.kr 15156065, exploratory only). Use is subject to each provider's terms.

`results/revision/R2a_stockpile_candidates.csv`, `R2b_stockpile_lines.csv`: 정부 보도자료 인용, 출처 표시 (quoted government press releases; each row gives its source URL in `url`). The Korea Policy Briefing (korea.kr) releases cited there carry KOGL Type 1 (공공누리 제1유형, attribution required); the Ministry of Oceans and Fisheries (mof.go.kr) release pages show no KOGL type and are covered by that site's copyright policy.

## License

Code: MIT License. Data are from public sources listed in the paper and are subject to their original terms.
