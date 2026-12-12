"""Post hoc monthly gross auction value of the fixed 116-series sample.

Run with python -m src.codex_revision.policy_totals. Amounts are observed
nominal KRW. The model describes time-series forecast errors in log totals.
It does not measure income net of costs or identify the effect of a policy.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.loader import load, load_confirm, verify_confirm_hash
from .r3 import KEY, N_BOOT, bootstrap_null, fit_predict, interval

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "revision" / "policy"
TRAIN = [2019, 2020, 2021, 2022]
PERIODS = [(1, 6), (7, 8), (9, 12)]


def monthly_totals() -> pd.DataFrame:
    cols = ["date", "sample", *KEY, "main_set", "sales", "kg"]
    discovery = load("panel_species_daily", columns=cols)
    confirm = load_confirm("panel_species_daily", columns=cols)
    universe = pd.MultiIndex.from_frame(discovery.loc[discovery.main_set.eq("Y"), KEY]).unique()
    if len(universe) != 116:
        raise ValueError("Expected 116 discovery series")
    daily = pd.concat([discovery, confirm], ignore_index=True)
    member = pd.MultiIndex.from_frame(daily[KEY]).isin(universe)
    if not np.array_equal(member, daily.main_set.eq("Y").to_numpy()):
        raise ValueError("Membership differs from the fixed discovery series")
    daily = daily.loc[member].copy()
    if daily.duplicated(["date", *KEY]).any() or daily[["date", *KEY]].isna().any().any():
        raise ValueError("Duplicate or missing series-day keys")
    amounts = daily[["sales", "kg"]].to_numpy()
    if not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError("Invalid transaction amounts")
    daily["month"] = daily.date.dt.to_period("M").dt.to_timestamp()
    per_series = daily.groupby(["month", *KEY]).agg(
        sales=("sales", "sum"), kg=("kg", "sum"), n_days=("date", "size"))
    monthly = per_series.groupby(level="month").agg(
        nominal_krw=("sales", "sum"), kg=("kg", "sum"),
        n_series=("sales", "size"), n_series_days=("n_days", "sum"))
    expected = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    if not monthly.index.equals(expected) or not monthly.n_series.eq(len(universe)).all():
        raise ValueError("Missing series-month in the fixed sample")
    if monthly.nominal_krw.sum() != daily.sales.sum() or not np.isclose(
            monthly.kg.sum(), daily.kg.sum(), rtol=1e-12):
        raise ValueError("Monthly and daily totals differ")
    return monthly


def summarize(monthly: pd.DataFrame, seed: int) -> pd.DataFrame:
    # Aggregate before taking logs. Each observed month receives equal weight.
    values = np.log(monthly[["nominal_krw"]])
    months, gaps, residuals, x, xp = fit_predict(values, TRAIN, [2023, 2024, 2025])
    null = bootstrap_null(residuals, x, xp, np.random.default_rng(seed))
    placebos = {year: fit_predict(values, [y for y in TRAIN if y != year], [year])[:2]
                for year in (2020, 2021, 2022)}
    rows = []
    for start, end in PERIODS:
        in_period = (months.year == 2023) & (months.month >= start) & (months.month <= end)
        gap = gaps[in_period].mean()
        lo, hi = interval(gap, null[:, in_period].mean(axis=1))
        selected = monthly.loc[months[in_period]]
        previous = monthly.loc[months[in_period] - pd.DateOffset(years=1)]
        krw = int(selected.nominal_krw.sum())
        last_krw = int(previous.nominal_krw.sum())
        row = dict(period=f"2023-{start:02d}..{end:02d}", n_months=len(selected), n_series=116,
                   nominal_krw=krw, kg=selected.kg.sum(), same_months_2022_krw=last_krw,
                   nominal_krw_yoy_pct=100 * (krw / last_krw - 1),
                   mean_log_gap=gap, gap95_lo=lo, gap95_hi=hi,
                   geometric_gap_pct=100 * np.expm1(gap), gap95_lo_pct=100 * np.expm1(lo),
                   gap95_hi_pct=100 * np.expm1(hi), bootstrap_draws=N_BOOT, seed=seed)
        for year, (dates, errors) in placebos.items():
            row[f"loo_{year}_mean_log_gap"] = errors[(dates.month >= start) & (dates.month <= end)].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    before = verify_confirm_hash()
    if len(before) != 7 or not all(before.values()):
        raise RuntimeError("Expected seven verified confirmation files")
    seed = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["seed"]
    monthly = monthly_totals()
    periods = summarize(monthly, seed)
    if verify_confirm_hash() != before:
        raise RuntimeError("Confirmation file hashes changed")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [("totals_monthly", monthly.reset_index()), ("totals_periods", periods)]:
        table.insert(0, "analysis_status", "Post hoc exploratory analysis")
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m")
    print(periods.to_string(index=False))
    print("Verified 7 hashes before and after analysis and 84 x 116 complete series-months.")


if __name__ == "__main__":
    main()
