"""Post hoc H4 diagnostics for event-window spillovers and common shocks.

Run with python -m src.codex_revision.policy_lags. Both samples retain the H4
specification and discovery SDs. The stricter filter is applied after building
the calendar lags and price changes so filtering cannot create new lags.

The auxiliary Driscoll–Kraay covariance uses a daily calendar. A day with no
retained observations contributes zero to the sum of scores, so a deleted
interval does not make its two endpoints adjacent. No return or price is filled.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import t

from .r1 import SERIES, check_hashes, event_mask
from .review2_price import design

OUT = Path(__file__).resolve().parents[2] / "results/revision/policy"
STATUS = "사후(post hoc) 탐색 분석"
MARGIN = 0.005
CALENDAR = pd.date_range("2023-01-01", "2025-12-31", freq="D")


def _excluded_dates(index):
    counts = index.get_level_values("date").value_counts().sort_index()
    overlap = pd.DataFrame({
        f"lag_{k}": event_mask(counts.index - pd.Timedelta(days=k))
        for k in range(8)
    }, index=counts.index)
    if overlap.lag_0.any():
        raise ValueError("H4 outcome dates include an event window")
    removed = overlap.loc[overlap.any(axis=1)].copy()
    removed.insert(0, "n_obs", counts.reindex(removed.index))
    removed.insert(1, "lags_in_window", removed.filter(like="lag_").sum(axis=1))
    return removed.rename_axis("date")


def _daily_influence(x, fit):
    # Partial out the entity indicators, including the intercept. For each
    # attention sum, project the scores on its contrast before aggregating.
    slopes = x.drop(columns="const")
    within = (slopes - slopes.groupby(level="entity").transform("mean")).to_numpy()
    contrast = pd.DataFrame(0.0, index=slopes.columns, columns=SERIES)
    for name in SERIES:
        contrast.loc[[f"{name}_{k}" for k in range(8)], name] = 1.0
    directions = np.linalg.solve(within.T @ within, contrast.to_numpy())
    if not x.index.equals(fit.resids.index):
        raise ValueError("Unexpected H4 residual alignment")
    influence = (within @ directions) * fit.resids.to_numpy()[:, None]
    return pd.DataFrame(influence, index=x.index, columns=SERIES).groupby(level="date").sum()


def _bartlett_se(daily, bandwidth, scale):
    # The influence already contains (X'X)^(-1); the HAC meat uses sums.
    z = daily.to_numpy()
    variance = (z * z).sum(axis=0)
    for h in range(1, bandwidth + 1):
        variance += 2 * (1 - h / (bandwidth + 1)) * (z[h:] * z[:-h]).sum(axis=0)
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Invalid calendar HAC variance")
    return pd.Series(np.sqrt(scale * variance), index=daily.columns)


def _fit(y, x, sample, total):
    fit = PanelOLS(y, x, entity_effects=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)
    dates = y.index.get_level_values("date")
    n_series = y.index.get_level_values("entity").nunique()
    df = min(n_series, dates.nunique()) - 1
    if df != 115 or fit.nobs != len(y) or not dates.isin(CALENDAR).all():
        raise ValueError("Unexpected H4 sample or test degrees of freedom")
    # Match the PanelOLS residual degrees-of-freedom correction for the
    # regression and entity effects. Inference uses t(115) for all methods.
    scale = fit.nobs / fit.df_resid
    daily = _daily_influence(x, fit).reindex(CALENDAR, fill_value=0.0)
    dk = {b: _bartlett_se(daily, b, scale) for b in (7, 14)}
    rows = []
    for name in SERIES:
        terms = [f"{name}_{k}" for k in range(8)]
        beta = fit.params.loc[terms].sum()
        clustered = np.sqrt(fit.cov.loc[terms, terms].to_numpy().sum())
        methods = [("two_way_entity_date", None, clustered)]
        methods.extend(("DK_Bartlett_calendar", b, values[name]) for b, values in dk.items())
        for method, bandwidth, se in methods:
            radius = t.ppf(.95, df) * se
            p_eq = t.sf((MARGIN - abs(beta)) / se, df)
            rows.append({
                "analysis_status": STATUS, "sample": sample, "attention": name,
                "se_method": method, "bandwidth_calendar_days": bandwidth,
                "n_obs": fit.nobs, "n_removed_vs_H4": total - fit.nobs,
                "n_series": n_series, "n_dates": dates.nunique(),
                "n_calendar_days": len(CALENDAR), "df_t": df,
                "sum_beta": beta, "se": se, "ci90_lo": beta - radius,
                "ci90_hi": beta + radius, "p_two_sided": 2 * t.sf(abs(beta / se), df),
                "p_tost": p_eq, "tost_margin": MARGIN, "tost_pass": p_eq < .05,
                "min_equiv_bound": abs(beta) + radius,
            })
    return rows


def compute():
    before = check_hashes()
    y, x, _ = design()
    removed = _excluded_dates(y.index)
    keep = ~y.index.get_level_values("date").isin(removed.index)
    if len(y) != 117218 or (~keep).sum() != 1546 or removed.n_obs.sum() != (~keep).sum():
        raise ValueError("Unexpected event-window overlap count")
    rows = _fit(y, x, "H4_outcome_outside", len(y))
    rows += _fit(y.loc[keep], x.loc[keep], "all_lags_0_7_outside", len(y))
    frame = pd.DataFrame(rows)
    frame["bandwidth_calendar_days"] = frame.bandwidth_calendar_days.astype("Int64")
    removed = removed.reset_index()
    removed.insert(0, "analysis_status", STATUS)
    if check_hashes() != before:
        raise RuntimeError("Confirmation hashes changed")
    return {"lags_h4": frame, "lags_excluded_dates": removed}


def main():
    tables = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        frame.to_csv(OUT / f"{filename}.csv", index=False, encoding="utf-8-sig")
    print(tables["lags_h4"].to_string(index=False))


if __name__ == "__main__":
    main()
