"""Independent R3 replication from results/revision/revision_summary.md only.

No Claude analysis module is imported. Analysis inputs use the public loader.
Run: python -m src.codex_revision.r3
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.loader import load, load_confirm, verify_confirm_hash

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision" / "codex"
STATUS = "사후(post hoc) 탐색 분석 · Codex 독립 재현"
SEED = 42
N_BOOT = 1000
KEY = ["species_code", "state_code"]


def monthly_inputs() -> dict[str, pd.DataFrame]:
    columns = ["date", "sample", "species_code", "state_code", "main_set", "price_kg", "kg"]
    discovery = load("panel_species_daily", columns=columns)
    confirm = load_confirm("panel_species_daily", columns=columns)
    d = pd.concat([discovery, confirm], ignore_index=True)
    d = d.loc[d.main_set.eq("Y")].copy()
    assert d[KEY].drop_duplicates().shape[0] == 116
    assert np.isfinite(d[["price_kg", "kg"]]).all().all()
    assert d[["price_kg", "kg"]].gt(0).all().all()
    d["month"] = d.date.dt.to_period("M").dt.to_timestamp()
    d["log_price"] = np.log(d.price_kg)
    m = d.groupby(["month"] + KEY, sort=True).agg(
        log_price=("log_price", "mean"), kg=("kg", "sum")
    ).reset_index()
    m["log_kg"] = np.log(m.kg)
    expected = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    result = {}
    for outcome in ["log_price", "log_kg"]:
        a = m.pivot(index="month", columns=KEY, values=outcome).reindex(expected)
        assert a.shape == (84, 116) and a.notna().all().all()
        result[outcome] = a
    return result


def design(months: pd.DatetimeIndex) -> np.ndarray:
    seasonal = np.eye(12, dtype=float)[months.month.to_numpy() - 1]
    trend = (months.year.to_numpy() - 2019) * 12 + months.month.to_numpy() - 1
    return np.column_stack([seasonal, trend.astype(float)])


def fit_predict(a: pd.DataFrame, train_years: list[int], test_years: list[int]):
    train = a.loc[a.index.year.isin(train_years)]
    test = a.loc[a.index.year.isin(test_years)]
    x, xp = design(train.index), design(test.index)
    beta, _, rank, _ = np.linalg.lstsq(x, train.to_numpy(), rcond=None)
    assert rank == 13
    fitted = x @ beta
    pred = xp @ beta
    residuals = train.to_numpy() - fitted
    gap = (test.to_numpy() - pred).mean(axis=1)
    return test.index, gap, residuals, x, xp


def bootstrap_null(residuals: np.ndarray, x: np.ndarray, xp: np.ndarray,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Month vector bootstrap; iid training/prediction draws, raw OLS residuals.

    The design is shared by all 116 complete series. Averaging their refitted
    predictions equals refitting the average response, so this computes the
    exact mean gap of the 116 bootstrap fits without redundant matrix products.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)  # Primary: reset each outcome, fixed before comparison.
    average_residual = residuals.mean(axis=1)
    prediction_operator = xp @ np.linalg.pinv(x)
    null = np.empty((N_BOOT, len(xp)))
    for b in range(N_BOOT):
        train_draw = rng.integers(0, len(x), size=len(x))
        future_draw = rng.integers(0, len(x), size=len(xp))
        refit_change = prediction_operator @ average_residual[train_draw]
        null[b] = average_residual[future_draw] - refit_change
    return null


def interval(gap, null: np.ndarray):
    qlo, qhi = np.quantile(null, [0.025, 0.975], axis=0, method="linear")
    return gap - qhi, gap - qlo


def period_masks(months: pd.DatetimeIndex):
    return {
        "2023-01~06": (months.year == 2023) & (months.month <= 6),
        "2023-07~08": (months.year == 2023) & months.month.isin([7, 8]),
        "2023-09~12": (months.year == 2023) & (months.month >= 9),
        "2024": months.year == 2024,
        "2025": months.year == 2025,
    }


def calculate(matrices: dict[str, pd.DataFrame], shared_rng: np.random.Generator | None = None):
    monthly, periods, placebo, comparison = [], [], [], []
    for outcome, a in matrices.items():
        months, gap, residual, x, xp = fit_predict(a, [2019, 2020, 2021, 2022], [2023, 2024, 2025])
        null = bootstrap_null(residual, x, xp, rng=shared_rng)
        lo, hi = interval(gap, null)
        rmse = float(np.sqrt(np.mean(residual ** 2)))
        monthly.append(pd.DataFrame({"month": months.strftime("%Y-%m"), "n_series": 116,
                                     "gap_mean": gap, "ci95_lo": lo, "ci95_hi": hi, "outcome": outcome}))
        for label, mask in period_masks(months).items():
            g = float(gap[mask].mean())
            lower, upper = interval(g, null[:, mask].mean(axis=1))
            periods.append({"outcome": outcome, "period": label, "gap_mean": g,
                            "ci95_lo": lower, "ci95_hi": upper, "n_months": int(mask.sum()),
                            "train_resid_rmse_series_month": rmse})

        fold_values = {}
        main_2023 = months.year == 2023
        placebo.append({"outcome": outcome, "role": "2023_main_4year", "held_out_year": 2023,
                        "train_years": "2019,2020,2021,2022",
                        "jul_aug": float(gap[main_2023 & months.month.isin([7, 8])].mean()),
                        "sep_dec": float(gap[main_2023 & (months.month >= 9)].mean()),
                        "jan_jun": float(gap[main_2023 & (months.month <= 6)].mean()), "n_series": 116})
        for year in [2020, 2021, 2022, 2023]:
            years = [y for y in [2019, 2020, 2021, 2022] if y != year] if year != 2023 else [2020, 2021, 2022]
            held_months, held_gap, *_ = fit_predict(a, years, [year])
            values = {"jul_aug": float(held_gap[held_months.month.isin([7, 8])].mean()),
                      "sep_dec": float(held_gap[held_months.month >= 9].mean()),
                      "jan_jun": float(held_gap[held_months.month <= 6].mean())}
            fold_values[year] = values
            placebo.append({"outcome": outcome, "role": "placebo" if year < 2023 else "2023_matched_3year",
                            "held_out_year": year, "train_years": ",".join(map(str, years)), **values, "n_series": 116})
        for short, selected in [("jul_aug", months.month.isin([7, 8])), ("sep_dec", months.month >= 9)]:
            pv = np.array([fold_values[y][short] for y in [2020, 2021, 2022]])
            for version, value in [("R3_4year", float(gap[(months.year == 2023) & selected].mean())),
                                   ("matched_3year", fold_values[2023][short])]:
                extreme = int((np.abs(pv) >= abs(value)).sum())
                comparison.append({"outcome": outcome, "period": short, "value_2023": value,
                                   "version_2023": version, "placebo_2020": pv[0], "placebo_2021": pv[1],
                                   "placebo_2022": pv[2], "placebo_mean": float(pv.mean()),
                                   "placebo_sd": float(pv.std(ddof=1)),
                                   "z_vs_placebo": float((value - pv.mean()) / pv.std(ddof=1)),
                                   "abs_2023_over_max_abs_placebo": float(abs(value) / np.abs(pv).max()),
                                   "n_placebo_as_or_more_extreme": extreme,
                                   "empirical_p_two_sided": (extreme + 1) / 4})
    return {"R3a_monthly_gap.csv": pd.concat(monthly, ignore_index=True),
            "R3b_gap_periods.csv": pd.DataFrame(periods),
            "R3c_placebo_years.csv": pd.DataFrame(placebo),
            "R3d_placebo_compare.csv": pd.DataFrame(comparison)}


def canonical_reference(filename: str) -> pd.DataFrame:
    """Read permitted published results only after independent estimates exist."""
    c = pd.read_csv(ROOT / "results" / "revision" / filename)
    c["outcome"] = c.outcome.map(lambda v: "log_price" if "price" in v else "log_kg")
    if "month" in c:
        c["month"] = pd.to_datetime(c.month).dt.strftime("%Y-%m")
    if filename.startswith("R3b"):
        c["period"] = c.period.map({"2023-01..2023-06": "2023-01~06", "2023-07..2023-08": "2023-07~08",
                                    "2023-09..2023-12 (key)": "2023-09~12", "2024-01..2024-12": "2024",
                                    "2025-01..2025-12": "2025"})
        assert c.period.notna().all()
    if "role" in c:
        c["role"] = c.role.map({"placebo": "placebo", "2023 (main R3, 4 training years)": "2023_main_4year",
                                "2023 (3 training years, matched)": "2023_matched_3year"})
        assert c.role.notna().all()
    if "version_2023" in c:
        c["version_2023"] = c.version_2023.map({"2023 (main R3, 4 training years)": "R3_4year",
                                                "2023 (3 training years, matched)": "matched_3year"})
        assert c.version_2023.notna().all()
    return c


def compare(tables: dict[str, pd.DataFrame], continuous: dict[str, pd.DataFrame]):
    rows, sensitivity = [], []
    keys = {"R3a_monthly_gap.csv": ["outcome", "month"],
            "R3b_gap_periods.csv": ["outcome", "period"],
            "R3c_placebo_years.csv": ["outcome", "role", "held_out_year"],
            "R3d_placebo_compare.csv": ["outcome", "period", "version_2023"]}
    for filename, d in tables.items():
        c = canonical_reference(filename)
        k = keys[filename]
        cc = c.set_index(k).sort_index()
        dd = d.set_index(k).sort_index()
        aa = continuous[filename].set_index(k).sort_index()
        assert cc.index.is_unique and dd.index.is_unique and cc.index.equals(dd.index)
        metrics = [v for v in c.columns if v not in k + ["analysis_status"]]
        for index in cc.index:
            item = "|".join(map(str, index))
            for metric in metrics:
                cv, dv, av = cc.at[index, metric], dd.at[index, metric], aa.at[index, metric]
                if metric == "train_years":
                    difference = 0.0 if str(cv) == str(dv) else np.nan
                    reason = "학습 연도 일치" if str(cv) == str(dv) else "학습 연도 불일치"
                else:
                    cv, dv, av = float(cv), float(dv), float(av)
                    difference = dv - cv
                    if abs(difference) <= 1e-10:
                        reason = "수치 일치 (허용오차 1e-10)"
                    elif metric in ["ci95_lo", "ci95_hi"] and abs(av - cv) <= 1e-10:
                        reason = "결과변수별 seed 재설정 차이; 연속 PCG64 난수열 진단에서 일치"
                    else:
                        reason = "남은 차이: 추가 검토 필요"
                rows.append({"analysis": filename[:3], "item": item, "metric": metric,
                             "claude": cv, "codex": dv, "difference": difference, "reason": reason})
                if metric in ["ci95_lo", "ci95_hi"]:
                    sensitivity.append({"analysis": filename[:3], "item": item, "metric": metric,
                                        "claude": cv, "codex_reset_rng": dv, "codex_continuous_rng": av,
                                        "difference_reset_rng": dv - cv, "difference_continuous_rng": av - cv})
            if "ci95_lo" in metrics:
                cv = bool(cc.at[index, "ci95_lo"] <= 0 <= cc.at[index, "ci95_hi"])
                dv = bool(dd.at[index, "ci95_lo"] <= 0 <= dd.at[index, "ci95_hi"])
                av = bool(aa.at[index, "ci95_lo"] <= 0 <= aa.at[index, "ci95_hi"])
                reason = "0 포함 판정 일치" if cv == dv else "seed 재설정으로 월별 0 포함 판정 변경; 연속 난수열에서 일치"
                rows.append({"analysis": filename[:3], "item": item, "metric": "ci95_contains_zero",
                             "claude": int(cv), "codex": int(dv), "difference": int(dv) - int(cv), "reason": reason})
                sensitivity.append({"analysis": filename[:3], "item": item, "metric": "ci95_contains_zero",
                                    "claude": int(cv), "codex_reset_rng": int(dv), "codex_continuous_rng": int(av),
                                    "difference_reset_rng": int(dv) - int(cv), "difference_continuous_rng": int(av) - int(cv)})
    return pd.DataFrame(rows), pd.DataFrame(sensitivity)


def notes(comparison: pd.DataFrame, sensitivity: pd.DataFrame, hash_count: int) -> str:
    numeric = comparison[comparison.metric.ne("train_years")]
    mismatch = numeric.difference.abs().gt(1e-10)
    ci = sensitivity[sensitivity.metric.isin(["ci95_lo", "ci95_hi"])]
    deterministic = numeric[~numeric.metric.isin(["ci95_lo", "ci95_hi", "ci95_contains_zero"])]
    return f"""# R3 독립 재현 메모

작성일: 2026-12-12. 이 분석은 사후 탐색 분석이며 H1–H6 판정을 바꾸지 않는다.

독립 점추정치와 위약 결과가 재현됐다. 최초 구현의 물량 부트스트랩 구간에는 난수 초기화 위치에 따른 차이가 있다. 같은 seed 42를 단가에서 물량으로 이어 쓰는 진단에서는 모든 구간이 계산 정밀도 안에서 일치했다.

## 자료와 실행

- 분석 설명은 `results/revision/revision_summary.md`의 R3와 위약 절만 사용했다. `src/09_revision/`, `src/06_confirm/`, 다른 Claude 분석 소스는 열지 않았다.
- 자료는 `src.loader.load()`와 `load_confirm()`로 읽었다. 시작·계산 후·종료 SHA-256 검사에서 확인 파일 {hash_count}개 모두 일치했다. raw에는 접근하지 않았다.
- `main_set=Y` 계열은 116개이며, 발견 48개월×116 및 확인 36개월×116의 모든 월 셀이 존재했다. 가격·물량 결측과 비양수는 0행이다.
- 실행: `.venv/Scripts/python.exe -B -m src.codex_revision.r3`.
- R3a–d는 최초 독립 추정 결과다. `r3_comparison.csv`는 참조표와의 셀별 비교다. `R3e_rng_sensitivity.csv`는 난수 초기화 위치만 바꾼 진단이다.

## 비교 전에 고정한 계산 선택

월 가격은 일별 log 단가의 산술평균, 월 물량은 kg 합의 자연로그다. 12개 월 더미와 2019년 1월부터의 연속 월 추세를 모든 계열에 OLS로 각각 적합했다. gap은 실제−예측을 116개 계열에 동일 가중 평균했다. 위약은 2020·2021·2022년을 각각 빼고 나머지 발견 3년으로 학습했다. 2023년에는 4년 학습과 2020–2022의 3년 학습을 모두 계산했다.

부트스트랩은 학습 48개월의 전 계열 잔차 벡터를 한 블록으로 잡고, 매 반복에서 학습 48개와 예측 36개의 월 블록을 각각 독립 복원추출했다. 원 OLS 잔차를 쓰고 자유도 배율은 적용하지 않았다. 같은 월의 계열 간 관계는 유지된다. `default_rng(42)`를 결과변수마다 새로 만들고 1,000회 계산했다. 한 반복에서는 학습 인덱스를 먼저, 예측 인덱스를 뒤에 뽑았다. 월별 null gap은 재표집 미래 잔차−재적합에 따른 예측 변화다. 95% 구간은 관측 gap에서 null 분포의 97.5%·2.5% 분위수를 각각 뺀 값이다. 기간평균 구간은 같은 반복의 월별 null gap을 먼저 기간평균한 뒤 구했다. 분위수는 선형 보간이다.

위약 SD는 ddof=1, z는 (2023 gap−위약 평균)/위약 SD, 경험적 양측 p는 (절댓값이 2023 이상인 위약 수+1)/(3+1)로 계산했다.

## 숫자 대조

- 비교 {len(comparison)}셀: 수치·판정 {len(numeric)}셀, 학습 연도 문자열 {int(comparison.metric.eq('train_years').sum())}셀. 행 키는 설명에 맞게 정규화하고 전체 일대일 대응을 검사했다. 분석 상태 안내문과 행 식별 라벨은 비교 셀 수에 포함하지 않았다.
- 월별·기간별 gap, RMSE, 위약 값과 위약 통계의 최대 절대 차이: {deterministic.difference.abs().max():.3g}.
- 최초 구현의 수치·판정 차이는 {int(mismatch.sum())}셀이다. 물량 95% 구간 끝점 82셀과 2023년 3월 물량의 0 포함 여부 1셀이다.
- 기간평균 구간 10개의 0 포함 판정은 모두 같다. 단가 2023년 7–8월과 물량 2024년은 두 구현 모두 0 아래다. 나머지 8개는 0을 포함한다.
- 월별 2023년 3월 물량: Claude [0.0028996924, 0.3138251679], 최초 독립 [-0.0004586200, 0.3325955616]. 이 한 달의 0 포함 여부가 바뀐다.
- 핵심 2023년 9–12월: 단가 gap −0.0278522848, 양쪽 구간 [-0.0705414125, 0.0138139581]. 물량 gap −0.0681718816, Claude 구간 [-0.1521710716, 0.0215156002], 최초 독립 구간 [-0.1556814155, 0.0201693479].

## 난수 진단과 남는 설명 범위

최초 결과를 보존하고 진단에서 한 가지를 바꿨다. PCG64 난수 생성기 하나를 seed 42로 만들고, 단가 1,000회에서 쓴 다음 상태를 물량 1,000회로 이어 넘겼다. 블록 추출 순서, 모형, 잔차, 분위수 방식, 구간 방향은 그대로 유지했다. 모든 월별·기간별 구간 끝점의 최대 차이는 {ci.difference_continuous_rng.abs().max():.3g}로 줄었고, 0 포함 판정도 전부 일치했다.

확인된 것은 이 단일 변경이 참조표의 차이를 계산 정밀도까지 해소한다는 실험 결과다. Claude의 실제 난수 관리 구현은 소스를 열지 않아 직접 확인하지 않았다. 요약문에는 RNG 종류, 결과변수 사이 초기화 위치, 인덱스 추출 순서, 구간 부호 방향, 잔차 자유도 보정 여부가 고정돼 있지 않다. 재현 설명에는 이 선택들을 추가할 필요가 있다. 수치 일치에 맞추어 최초 추정치를 덮어쓰지 않았다.
"""


def main() -> None:
    initial_hashes = verify_confirm_hash()
    assert initial_hashes and all(initial_hashes.values())
    matrices = monthly_inputs()
    tables = calculate(matrices)
    # Diagnostic only, added after primary outputs were fixed and compared.
    continuous = calculate(matrices, shared_rng=np.random.default_rng(SEED))
    comparison, sensitivity = compare(tables, continuous)
    checked_hashes = verify_confirm_hash()
    assert checked_hashes == initial_hashes
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        frame = frame.copy()
        frame.insert(0, "analysis_status", STATUS)
        frame.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
    comparison.to_csv(OUT / "r3_comparison.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(OUT / "R3e_rng_sensitivity.csv", index=False, encoding="utf-8-sig")
    (OUT / "r3_notes.md").write_text(notes(comparison, sensitivity, len(initial_hashes)), encoding="utf-8")
    print(tables["R3b_gap_periods.csv"].to_json(orient="records", force_ascii=False))
    final_hashes = verify_confirm_hash()
    assert final_hashes == initial_hashes
    print(json.dumps({"hash_files_checked": len(final_hashes), "all_match": all(final_hashes.values()),
                      "seed": SEED, "bootstrap_reps": N_BOOT, "outputs": list(tables),
                      "comparison_rows": len(comparison),
                      "primary_mismatches": int(comparison.difference.abs().gt(1e-10).sum()),
                      "continuous_rng_max_diff": float(sensitivity.difference_continuous_rng.abs().max())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
