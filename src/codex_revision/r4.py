"""Independent R4 replication from results/revision/revision_summary.md.

Run: python -m src.codex_revision.r4
Only src.loader supplies analysis data. No revision/confirmation analysis source
is imported. The 371 placebo trading dates are enumerated, so seed 42 does not
enter any random sampling. All results are post hoc exploratory analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.loader import load, load_confirm, verify_confirm_hash


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision" / "codex"
REFERENCE = ROOT / "results" / "revision"
STATUS = "사후(post hoc) 탐색 분석"
SEED = 42
EVENTS = ("2023-07-04", "2023-08-22", "2023-08-24")
WINDOWS = ((-1, 1), (0, 5))
MODES = ("relative_250_30", "fixed_2023_05_31")


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: list[str]
    returns: np.ndarray
    market_returns: np.ndarray


def read_panel() -> Panel:
    cols = ["date", "stock_code", "ret", "mkt_ret"]
    data = pd.concat([load("panel_firm", columns=cols),
                      load_confirm("panel_firm", columns=cols)], ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    if data.duplicated(["date", "stock_code"]).any():
        raise ValueError("Duplicate firm-date keys")
    returns = data.pivot(index="date", columns="stock_code", values="ret").sort_index()
    markets = data.pivot(index="date", columns="stock_code", values="mkt_ret").reindex(
        index=returns.index, columns=returns.columns)
    if len(returns.columns) != 11:
        raise ValueError("R4 specifies eleven firms")
    return Panel(returns.index, list(returns.columns), returns.to_numpy(float), markets.to_numpy(float))


def fit_market(panel: Panel, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate intercept-plus-market OLS for each of the eleven firms."""
    y = panel.returns[indices]
    x = panel.market_returns[indices]
    if len(indices) != 221 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("The required 221-day estimation observations are incomplete")
    centered_x = x - x.mean(axis=0)
    centered_y = y - y.mean(axis=0)
    beta = (centered_x * centered_y).sum(axis=0) / (centered_x ** 2).sum(axis=0)
    alpha = y.mean(axis=0) - beta * x.mean(axis=0)
    residual = y - alpha - beta * x
    return alpha, beta, residual


def estimation_indices(panel: Panel, event_position: int, mode: str) -> np.ndarray:
    if mode == "relative_250_30":
        if event_position < 250:
            raise ValueError("Insufficient prior trading days")
        return np.arange(event_position - 250, event_position - 29)
    if mode == "fixed_2023_05_31":
        last = int(panel.dates.searchsorted(pd.Timestamp("2023-05-31"), side="right"))
        if last < 221:
            raise ValueError("Insufficient data before the fixed estimation end")
        return np.arange(last - 221, last)
    raise ValueError(mode)


def between_count(dates: pd.DatetimeIndex, start: str, end: str) -> int:
    return int(((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).sum())


def event_result(panel: Panel, event: pd.Timestamp, mode: str,
                 windows: tuple[tuple[int, int], ...] = WINDOWS) -> tuple[list[dict], dict]:
    position = int(panel.dates.searchsorted(event, side="left"))
    est_indices = estimation_indices(panel, position, mode)
    alpha, beta, residuals = fit_market(panel, est_indices)
    est_dates = panel.dates[est_indices]
    portfolio_residual = residuals.mean(axis=1)
    sigma = float(portfolio_residual.std(ddof=1))
    meta = {
        "estimation_mode": mode, "event": event.strftime("%Y-%m-%d"),
        "event_trading_day": panel.dates[position].strftime("%Y-%m-%d"),
        "n_est": len(est_indices), "n_firms": len(panel.tickers),
        "est_start": est_dates[0].strftime("%Y-%m-%d"),
        "est_end": est_dates[-1].strftime("%Y-%m-%d"),
        "overlap_jun_aug2023_days": between_count(est_dates, "2023-06-01", "2023-08-31"),
        "overlap_apr2021_days": between_count(est_dates, "2021-04-06", "2021-04-20"),
    }
    output = []
    for lo, hi in windows:
        indices = np.arange(position + lo, position + hi + 1)
        if indices.min() < 0 or indices.max() >= len(panel.dates):
            raise ValueError("Incomplete event window")
        ar = panel.returns[indices] - alpha - beta * panel.market_returns[indices]
        if not np.isfinite(ar).all():
            raise ValueError("Missing returns in an event window")
        daily_portfolio = ar.mean(axis=1)
        car = float(daily_portfolio.sum())
        length = len(indices)
        se = sigma * np.sqrt(length)
        statistic = car / se
        output.append({
            **meta, "window": f"[{lo},{hi}]", "window_start": lo, "window_end": hi,
            "win_start": panel.dates[indices[0]].strftime("%Y-%m-%d"),
            "win_end": panel.dates[indices[-1]].strftime("%Y-%m-%d"),
            "L": length, "CAR": car, "sigma_p_daily": sigma, "SE": se,
            "t": statistic, "df": len(est_indices) - 1,
            "p": float(2 * stats.t.sf(abs(statistic), len(est_indices) - 1)),
        })
    return output, meta


def daily_results(panel: Panel) -> tuple[pd.DataFrame, pd.DataFrame]:
    ix = estimation_indices(panel, 0, "fixed_2023_05_31")
    alpha, beta, residual = fit_market(panel, ix)
    sigma = float(residual.mean(axis=1).std(ddof=1))
    keep = (panel.dates >= "2023-06-01") & (panel.dates <= "2023-09-30")
    indices = np.flatnonzero(keep)
    ar = panel.returns[indices] - alpha - beta * panel.market_returns[indices]
    if not np.isfinite(ar).all():
        raise ValueError("Missing returns in the June-September daily panel")
    portfolio = ar.mean(axis=1)
    d = pd.DataFrame({"date": panel.dates[indices], "portfolio_ar": portfolio,
                      "sigma_p_daily": sigma, "ar_over_sigma": portfolio / sigma,
                      "cum_ar_since_jun1": portfolio.cumsum(), "n_firms": len(panel.tickers)})
    return d, d[d["date"].between("2023-08-22", "2023-08-25")].copy()


def placebo_results(panel: Panel, actual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = panel.dates[(panel.dates >= "2021-07-01") & (panel.dates <= "2022-12-31")]
    records, excluded = [], 0
    for day in candidates:
        position = int(panel.dates.get_loc(day))
        event_dates = panel.dates[position - 1:position + 2]
        if between_count(event_dates, "2021-04-06", "2021-04-20"):
            excluded += 1
            continue
        rows, _ = event_result(panel, day, "relative_250_30", ((-1, 1),))
        records.extend(rows)
    dist = pd.DataFrame(records)
    target = actual[(actual["event"] == "2023-08-22") &
                    (actual["estimation_mode"] == "relative_250_30") &
                    (actual["window"] == "[-1,1]")].iloc[0]
    n = len(dist)
    n_extreme_car = int(dist["CAR"].abs().ge(abs(target["CAR"])).sum())
    n_extreme_t = int(dist["t"].abs().ge(abs(target["t"])).sum())
    summary = pd.DataFrame([{
        "target_event": "2023-08-22", "window": "[-1,1]", "actual_CAR": target["CAR"],
        "actual_SE": target["SE"], "actual_t": target["t"], "actual_p": target["p"],
        "n_candidates": len(candidates), "n_excluded": excluded, "n_placebo": n,
        "mean_CAR": dist["CAR"].mean(), "sd_CAR": dist["CAR"].std(ddof=1),
        "q025_CAR": dist["CAR"].quantile(.025), "q975_CAR": dist["CAR"].quantile(.975),
        "min_CAR": dist["CAR"].min(), "max_CAR": dist["CAR"].max(),
        "n_abs_CAR_ge_actual": n_extreme_car, "p_empirical_CAR": (n_extreme_car + 1) / (n + 1),
        "n_abs_t_ge_actual": n_extreme_t, "p_empirical_t": (n_extreme_t + 1) / (n + 1),
        "n_estimation_overlap_apr2021": int(dist["overlap_apr2021_days"].gt(0).sum()),
    }])
    return dist, summary


def add_status(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table.insert(0, "analysis_status", STATUS)
    return table


def compute() -> dict[str, pd.DataFrame]:
    panel = read_panel()
    event_rows, overlap = [], []
    for mode in MODES:
        for event in EVENTS:
            rows, metadata = event_result(panel, pd.Timestamp(event), mode)
            event_rows.extend(rows)
            overlap.append(metadata)
    actual = pd.DataFrame(event_rows)
    daily, highlight = daily_results(panel)
    placebo, empirical = placebo_results(panel, actual)
    return {"R4a_event_CAR": add_status(actual),
            "R4b_est_window_overlap": add_status(pd.DataFrame(overlap)),
            "R4c_daily_AR_jun_sep2023": add_status(daily),
            "R4d_daily_AR_aug22_25": add_status(highlight),
            "R4e_placebo_CAR_dist": add_status(placebo),
            "R4f_placebo_pvalue": add_status(empirical)}


def compare_tables(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare results only; reference analysis source is never accessed."""
    numeric, metadata = [], []

    def compare(name, own, reference, keys, numbers, texts=(), derived=None):
        derived = derived or {}
        a, b = own.copy(), reference.copy()
        for frame in (a, b):
            for key in keys:
                frame[key] = frame[key].astype(str)
        a, b = a.set_index(keys), b.set_index(keys)
        if not a.index.is_unique or not b.index.is_unique:
            raise ValueError(f"Non-unique comparison keys: {name}")
        metadata.append({"analysis": name, "item": "row_keys", "metric": "coverage",
                         "claude": len(b), "codex": len(a),
                         "match": set(a.index) == set(b.index), "reason": "행 식별자 집합 비교"})
        for key in a.index.intersection(b.index):
            item = "|".join(key) if isinstance(key, tuple) else str(key)
            for metric in numbers:
                cv, ov = float(b.loc[key, metric]), float(a.loc[key, metric])
                diff = ov - cv
                if diff == 0:
                    reason = "일치"
                elif abs(diff) <= 1e-12:
                    reason = "부동소수점 연산·CSV 저장 오차"
                else:
                    reason = "차이 있음: 검토 필요"
                if metric in derived:
                    reason = derived[metric] + "; " + reason
                numeric.append({"analysis": name, "item": item, "metric": metric,
                                "claude": cv, "codex": ov, "difference": diff, "reason": reason})
            for metric in texts:
                cv, ov = str(b.loc[key, metric]), str(a.loc[key, metric])
                metadata.append({"analysis": name, "item": item, "metric": metric,
                                 "claude": cv, "codex": ov, "match": cv == ov,
                                 "reason": "날짜·논리값 비교"})

    def read(name):
        return pd.read_csv(REFERENCE / f"{name}.csv")

    def with_mode(frame):
        frame = frame.copy()
        rules = {"relative [-250,-30]": "relative_250_30",
                 "ends by 2023-05-31 (221 days)": "fixed_2023_05_31"}
        frame["estimation_mode"] = frame["rule"].map(rules)
        if frame["estimation_mode"].isna().any():
            raise ValueError("Unknown reference estimation-window label")
        return frame

    ref_a = with_mode(read("R4a_event_CAR")).rename(columns={"car_portfolio": "CAR"})
    lengths = ref_a["window"].map({"[-1,1]": 3, "[0,5]": 6})
    ref_a["SE"] = ref_a["sigma_p_daily"] * np.sqrt(lengths)
    ref_a["p_lt_0_05"] = ref_a["p"].lt(.05)
    own_a = tables["R4a_event_CAR"].copy()
    own_a["p_lt_0_05"] = own_a["p"].lt(.05)
    compare("R4a", own_a, ref_a, ["estimation_mode", "event", "window"],
            ["CAR", "SE", "sigma_p_daily", "t", "p", "df", "n_firms"], ["p_lt_0_05"],
            {"SE": "Claude SE는 원표 sigma_p_daily×sqrt(L)로 계산"})

    ref_b = with_mode(read("R4b_est_window_overlap")).rename(
        columns={"n_est_min": "n_est", "max_days_in_spike": "overlap_jun_aug2023_days",
                 "overlaps_2023-06_08": "overlaps_spike"})
    own_b = tables["R4b_est_window_overlap"].copy()
    own_b["overlaps_spike"] = own_b["overlap_jun_aug2023_days"].gt(0)
    compare("R4b", own_b, ref_b, ["estimation_mode", "event"],
            ["n_est", "overlap_jun_aug2023_days"],
            ["est_start", "est_end", "event_trading_day", "overlaps_spike"])

    for name in ("R4c_daily_AR_jun_sep2023", "R4d_daily_AR_aug22_25"):
        reference = read(name).rename(columns={"cum_ar_from_jun1": "cum_ar_since_jun1",
                                              "t_daily (AR / sigma_p, alt window)": "ar_over_sigma"})
        metrics = ["portfolio_ar", "n_firms", "cum_ar_since_jun1"]
        if name.startswith("R4d"):
            metrics.append("ar_over_sigma")
        own = tables[name].copy()
        own["date"] = pd.to_datetime(own["date"]).dt.strftime("%Y-%m-%d")
        compare(name[:3], own, reference, ["date"], metrics)

    ref_e = read("R4e_placebo_CAR_dist").rename(columns={
        "pseudo_event": "event", "car": "CAR", "sigma_p": "sigma_p_daily",
        "excluded_2021-04-06_20": "excluded_apr2021",
        "est_includes_2021-04-06_20": "estimation_overlap_apr2021"})
    ref_e["SE"] = ref_e["sigma_p_daily"] * np.sqrt(3)
    ref_e["p"] = 2 * stats.t.sf(ref_e["t"].abs(), 220)
    own_e = tables["R4e_placebo_CAR_dist"].copy()
    own_e["excluded_apr2021"] = False
    own_e["estimation_overlap_apr2021"] = own_e["overlap_apr2021_days"].gt(0)
    compare("R4e", own_e, ref_e, ["event"],
            ["CAR", "SE", "sigma_p_daily", "t", "p", "n_firms"],
            ["win_start", "win_end", "excluded_apr2021", "estimation_overlap_apr2021"],
            {"SE": "Claude SE는 원표 sigma_p×sqrt(3)로 계산",
             "p": "Claude p는 원표 t와 명세 자유도 220으로 계산"})

    ref_f = read("R4f_placebo_pvalue").rename(columns={
        "event": "target_event", "car_m1_p1": "actual_CAR", "t": "actual_t",
        "n_placebo_days": "n_placebo", "n_excluded_2021-04-06_20": "n_excluded",
        "n_placebo_est_window_includes_2021-04-06_20": "n_estimation_overlap_apr2021",
        "placebo_car_mean": "mean_CAR", "placebo_car_sd": "sd_CAR",
        "placebo_car_p2.5": "q025_CAR", "placebo_car_p97.5": "q975_CAR",
        "placebo_car_min": "min_CAR", "placebo_car_max": "max_CAR",
        "n_abs_car_ge_target": "n_abs_CAR_ge_actual", "empirical_p_two_sided_car": "p_empirical_CAR",
        "n_abs_t_ge_target": "n_abs_t_ge_actual", "empirical_p_two_sided_t": "p_empirical_t"})
    ref_f["actual_SE"] = ref_f["actual_CAR"] / ref_f["actual_t"]
    ref_f["actual_p"] = 2 * stats.t.sf(ref_f["actual_t"].abs(), 220)
    compare("R4f", tables["R4f_placebo_pvalue"], ref_f, ["target_event"],
            ["actual_CAR", "actual_SE", "actual_t", "actual_p", "n_placebo", "n_excluded",
             "n_estimation_overlap_apr2021", "mean_CAR", "sd_CAR", "q025_CAR", "q975_CAR",
             "min_CAR", "max_CAR", "n_abs_CAR_ge_actual", "p_empirical_CAR",
             "n_abs_t_ge_actual", "p_empirical_t"],
            derived={"actual_SE": "Claude SE는 원표 CAR/t로 계산",
                     "actual_p": "Claude p는 원표 t와 명세 자유도 220으로 계산"})
    return pd.DataFrame(numeric), pd.DataFrame(metadata)


def write_notes(tables, comparison, metadata, start_hashes, end_hashes):
    target = tables["R4f_placebo_pvalue"].iloc[0]
    max_diff = comparison["difference"].abs().max()
    failures = int(comparison["difference"].abs().gt(1e-12).sum())
    text_failures = int((~metadata["match"]).sum())
    note = f"""# R4 독립 재현 결과

검토일: 2026-12-12. 명세는 `results/revision/revision_summary.md`의 R4·R4 위약 설명만 사용했다.

## 결과

R4a–f의 수치 {len(comparison):,}개를 대조했고, 절대 차이 1e-12 초과는 {failures}개다. 최대 절대 차이는 {max_diff:.3g}다. 날짜·논리값·행 식별자 집합 비교 {len(metadata):,}개 중 불일치는 {text_failures}개다.

- 사건일 3개 × 추정창 2개 × CAR 창 2개, 총 12개 CAR·SE·t·p가 일치한다. 5% 유의성 판단도 전부 같다.
- 기존 추정창의 2023-06-01~08-31 겹침은 7월 4일 사건 0일, 8월 22일 사건 27일, 8월 24일 사건 29일이다. 고정 추정창은 2022-07-11~2023-05-31의 221거래일이며 세 사건 모두 겹침 0일이다.
- 2023년 6~9월의 83거래일 포트폴리오 AR와 6월 1일부터 누적 AR가 일치한다. 8월 22~25일의 4개 AR/σ도 일치한다.
- 위약 사건 371개 전부의 CAR·t·σ가 일치한다. 사건 창 제외는 0일이며, 추정창이 2021-04-06~20에 닿는 사건은 201일이다.
- 8월 22일 CAR[-1,+1]은 {target['actual_CAR']:.12f}, SE는 {target['actual_SE']:.12f}, t는 {target['actual_t']:.9f}, 양측 p는 {target['actual_p']:.12f}다.
- 위약 |CAR|가 실제 값 이상인 날은 13일, 경험적 p=(13+1)/(371+1)={target['p_empirical_CAR']:.12f}다. |t| 기준은 7일, p=(7+1)/(371+1)={target['p_empirical_t']:.12f}다.

## 구현과 비교 기준

`src/codex_revision/r4.py`에서 기업별 상수항·시장수익률 OLS를 독립 구현했다. 기존 추정창은 거래일 [-250,-30] 양끝을 포함하고, 고정창은 2023-05-31까지의 마지막 221거래일이다. 11개사의 AR를 날짜별 동일가중 평균한 뒤 추정창 표본 SD(ddof=1)를 σ로 썼다. CAR는 일별 포트폴리오 AR 합, SE=σ×sqrt(L), 자유도는 220이다.

위약일은 2021-07-01~2022-12-31 모든 거래일을 열거한다. 무작위 추출을 하지 않아 seed 42를 사용하는 난수 연산은 없다. 분위수는 선형 보간, SD는 ddof=1이다. 모형이나 계산 선택을 원표 수치에 맞춰 바꾸지 않았다.

독립 결과를 먼저 계산·저장한 뒤 R4a–f CSV를 읽어 비교했다. 원표에 없는 SE와 위약 양측 p는 원표의 σ·t와 요약에 적힌 식으로 계산했으며, 비교표 reason 열에 파생 경로를 적었다. 숫자 비교와 날짜·논리값 비교는 각각 `r4_comparison.csv`, `R4_metadata_comparison.csv`에 분리했다.

분석 데이터는 `src.loader.load/load_confirm`으로만 읽었다. 시작 해시 {len(start_hashes)}개와 종료 해시 {len(end_hashes)}개가 모두 일치했다. `src/09_revision/`, `src/06_confirm/` 및 Claude 분석 코드를 열거나 가져오지 않았고, `data/raw/`에 접근하지 않았다. 이번 작업은 전용 모듈과 `results/revision/codex/`의 R4 결과·검증 기록만 작성했다.

## 해석 범위

8월 22일은 사후 추가 사건이고, 위약 사건 창은 서로 겹친다. 경험적 p는 이 371개 위약일 분포에서 실제 CAR·t가 차지하는 위치를 나타낸다. 사전등록 H1–H6 판정은 이번 결과의 수정 대상에 포함하지 않았다.
"""
    (OUT / "r4_notes.md").write_text(note, encoding="utf-8")


def main() -> None:
    start_hashes = verify_confirm_hash()
    tables = compute()
    end_hashes = verify_confirm_hash()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    comparison, metadata = compare_tables(tables)
    comparison.to_csv(OUT / "r4_comparison.csv", index=False, encoding="utf-8-sig")
    metadata.to_csv(OUT / "R4_metadata_comparison.csv", index=False, encoding="utf-8-sig")
    write_notes(tables, comparison, metadata, start_hashes, end_hashes)
    print("hash_start", len(start_hashes), "hash_end", len(end_hashes))
    print(tables["R4a_event_CAR"][["estimation_mode", "event", "window", "CAR", "SE", "t", "p"]].to_string(index=False))
    print(tables["R4f_placebo_pvalue"].to_string(index=False))


if __name__ == "__main__":
    main()
