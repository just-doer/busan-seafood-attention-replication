"""Post hoc changes in auction receipts, landed kilograms and unit prices.

Run from the repository root: python -m src.codex_revision.policy_receipts
Sales in KRW are observed on trading days only (data dictionary, section 5).
The three fits use identical regressors, rows and weights, so the point
estimates add in log units. Each outcome gets its own clustered inference.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from src.loader import load, load_confirm
from .policy_lags import CALENDAR, _bartlett_se
from .r1 import SERIES, check_hashes, event_mask
from .review2_price import design

OUT = Path(__file__).resolve().parents[2] / "results" / "revision" / "policy"
STATUS = "Post hoc exploratory analysis"
OUTCOMES = ["sales", "kg", "price_kg"]


def trade_panel(reader):
    columns = ["date", "sample", "species_code", "state_code", "main_set", *OUTCOMES]
    panel = reader("panel_species_daily", columns=columns)
    panel = panel.loc[panel.main_set.eq("Y")].copy()
    panel["entity"] = panel.species_code + "_" + panel.state_code
    panel = panel.set_index(["entity", "date"], verify_integrity=True).sort_index()
    if not (np.isfinite(panel[OUTCOMES]).all().all() and panel[OUTCOMES].gt(0).all().all()):
        raise ValueError("Invalid trading-day amounts")
    error = (panel.sales - panel.kg * panel.price_kg).abs()
    relative = (error / panel.sales).max()
    if relative > 1e-12:
        raise ValueError("Auction receipts do not match kg times KRW per kg")
    audit = dict(sample=panel["sample"].iloc[0], n_trades=len(panel),
                 n_series=panel.index.get_level_values("entity").nunique(),
                 sales_dtype=str(panel.sales.dtype), sales_unit="KRW",
                 kg_unit="kg", price_unit="KRW/kg", max_error_krw=error.max(),
                 max_relative_error=relative)
    return panel[OUTCOMES], audit


def matched_sample():
    discovery, before = trade_panel(load)
    confirm, after = trade_panel(load_confirm)
    weights = discovery.sales.groupby(level="entity").mean()
    if len(weights) != 116 or set(weights.index) != set(confirm.index.get_level_values("entity")):
        raise ValueError("Discovery and confirmation series differ")

    # Differencing precedes any event-window restriction. Retain exactly the H4
    # trading-day pairs, including the within-confirmation gap check in design().
    changes = np.log(confirm).groupby(level="entity").diff()
    price_change, x, _ = design()
    x = x.drop(columns="vol_shock")
    y = changes.loc[x.index]
    if not np.isfinite(y).all().all() or len(y) != 117218:
        raise ValueError("Incomplete matched H4 sample")
    np.testing.assert_allclose(y.price_kg, price_change, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y.sales, y.kg + y.price_kg, rtol=0, atol=1e-12)
    return y, x, weights, pd.DataFrame([before, after])


def receipts_hac(x, fit, w):
    """Daily scores for the two sales contrasts using a full calendar.

    WLS weights are fixed within each series, so weighted and ordinary
    within-series means coincide. Use raw residuals from PanelOLS and apply
    the observation weight exactly once in both the score and the bread.
    """
    if not fit.resids.index.equals(x.index):
        raise ValueError("Unaligned regression residuals")
    slopes = x.drop(columns="const")
    z = (slopes - slopes.groupby(level="entity").transform("mean")).to_numpy()
    if w is not None and not w.groupby(level="entity").nunique().eq(1).all():
        raise ValueError("Sales weights must be constant within each series")
    weight = np.ones(len(z)) if w is None else (w / w.mean()).to_numpy()
    contrast = pd.DataFrame(0.0, index=slopes.columns, columns=SERIES)
    for name in SERIES:
        contrast.loc[[f"{name}_{k}" for k in range(8)], name] = 1.0
    directions = np.linalg.solve(z.T @ (weight[:, None] * z), contrast.to_numpy())
    score = (z @ directions) * (weight * fit.resids.to_numpy())[:, None]
    daily = pd.DataFrame(score, index=x.index, columns=SERIES).groupby(level="date").sum()
    if not daily.index.isin(CALENDAR).all():
        raise ValueError("Unexpected dates outside confirmation calendar")
    # Only score sums are zero on dates without observations.
    daily = daily.reindex(CALENDAR, fill_value=0.0)
    return {b: _bartlett_se(daily, b, fit.nobs / fit.df_resid) for b in (7, 14)}


def estimate(y, x, sample, weighting, weights):
    entities, dates = x.index.get_level_values("entity"), x.index.get_level_values("date")
    df = min(entities.nunique(), dates.nunique()) - 1
    if df != 115 or not x.index.equals(y.index):
        raise ValueError("Inconsistent cluster counts or row alignment")
    w = None if weights is None else pd.Series(entities.map(weights), index=x.index)
    records, parameters = [], {}
    for outcome in OUTCOMES:
        fit = PanelOLS(y[outcome], x, weights=w, entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True, cluster_time=True)
        if fit.nobs != len(y):
            raise ValueError("Regression dropped trading days")
        parameters[outcome] = fit.params
        if outcome == "sales":
            sensitivity = receipts_hac(x, fit, w)
        cov = fit.cov
        for attention in SERIES:
            terms = [f"{attention}_{lag}" for lag in range(8)]
            beta = fit.params.loc[terms].sum()
            variance = cov.loc[terms, terms].to_numpy().sum()
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError("Invalid two-way clustered variance")
            se = np.sqrt(variance)
            radius = t.ppf(.975, df) * se
            lo, hi = beta - radius, beta + radius
            records.append(dict(
                sample=sample, weighting=weighting, attention=attention, outcome="dlog_" + outcome,
                n_obs=fit.nobs, n_series=entities.nunique(), n_dates=dates.nunique(), df_t=df,
                sum_beta=beta, se=se, ci95_lo=lo, ci95_hi=hi, p_two_sided=2*t.sf(abs(beta/se), df),
                effect_pct=100*np.expm1(beta), ci95_lo_pct=100*np.expm1(lo),
                ci95_hi_pct=100*np.expm1(hi)))
    residual = parameters["sales"] - parameters["kg"] - parameters["price_kg"]
    result = pd.DataFrame(records)
    by_attention = result.pivot(index="attention", columns="outcome", values="sum_beta")
    identity = by_attention.dlog_sales - by_attention.dlog_kg - by_attention.dlog_price_kg
    if max(residual.abs().max(), identity.abs().max()) > 1e-12:
        raise ValueError("Log receipts coefficient identity failed")
    result["sum_identity_error"] = result.attention.map(identity)
    hac = result.loc[result.outcome.eq("dlog_sales"), ["sample", "weighting", "attention"]].copy()
    hac["n_calendar_days"] = len(CALENDAR)
    for b, sd in sensitivity.items():
        se = hac.attention.map(sd)
        beta = result.loc[hac.index, "sum_beta"]
        radius = se * t.ppf(.975, df)
        hac[f"se_hac{b}"] = se
        hac[f"ci95_lo_hac{b}"] = beta - radius
        hac[f"ci95_hi_hac{b}"] = beta + radius
        hac[f"p_two_sided_hac{b}"] = 2*t.sf(abs(beta/se), df)
    return result, hac


def holm8(frame, column):
    """Post hoc family: two window rules × two weighting schemes × two attention measures."""
    if len(frame) != 8 or frame.duplicated(["sample", "weighting", "attention"]).any():
        raise ValueError("Expected eight different receipts contrasts")
    return multipletests(frame[column], method="holm")[1]


def main():
    hashes = check_hashes()
    y, x, weights, audit = matched_sample()
    dates = x.index.get_level_values("date")
    outside = ~np.logical_or.reduce([event_mask(dates - pd.Timedelta(days=k)) for k in range(8)])
    fits = []
    for sample, keep in [("outside_t", ~event_mask(dates)), ("outside_t_to_t_minus_7", outside)]:
        for label, w in [("unweighted", None), ("discovery_mean_trading_day_sales", weights)]:
            fits.append(estimate(y.loc[keep], x.loc[keep], sample, label, w))
    estimates = pd.concat([base for base, _ in fits], ignore_index=True)
    sales = estimates.outcome.eq("dlog_sales")
    estimates["holm_n"] = pd.Series(8, index=estimates.index[sales], dtype="Int64")
    estimates.loc[sales, "p_holm8"] = holm8(estimates.loc[sales], "p_two_sided")
    hac = pd.concat([diag for _, diag in fits], ignore_index=True)
    hac["holm_n"] = 8
    # Report each covariance sensitivity for the same eight coefficients.
    for b in (7, 14):
        hac[f"p_holm8_hac{b}"] = holm8(hac, f"p_two_sided_hac{b}")
    if check_hashes() != hashes:
        raise RuntimeError("Confirmation files changed during analysis")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [("receipts", estimates), ("receipts_audit", audit), ("receipts_hac", hac)]:
        table.insert(0, "analysis_status", STATUS)
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(estimates[["sample", "weighting", "attention", "outcome", "sum_beta",
                     "se", "ci95_lo", "ci95_hi", "p_two_sided"]].to_string(index=False))
    print("Max absolute coefficient sum discrepancy:", estimates.sum_identity_error.abs().max())


if __name__ == "__main__":
    main()
