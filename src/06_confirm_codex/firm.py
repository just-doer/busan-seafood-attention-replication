"""Independent firm replication from the three frozen specification documents.

No imports from src.05_discover or src.06_confirm. Data enter only through
src.loader. Choices fixed before observing comparison outputs: sample SD
(ddof=1), date-cluster covariance with its finite-sample correction, normal
two-sided regression p values, and 500 date permutations with seed 42.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.loader import load, load_confirm, verify_confirm_hash
from .common import attention_features, in_event_window


EVENTS = ("2023-07-04", "2023-08-24")
WINDOWS = ((-1, 1), (0, 5))
VARIABLES = tuple(f"abn_{source}_{lag}" for source in ("search", "news")
                  for lag in ("l0", "l1", "cum7"))
SHARES = ("sh_distant", "sh_coastal", "sh_surimi", "sh_proc_other")
N_PERM = 500
SEED = 42
OUT = Path(__file__).resolve().parents[2] / "output" / "confirm_codex"


def _holm(table: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    table = table.copy()
    table["p_holm"] = np.nan
    groups = [(None, table)] if group is None else table.groupby(group, sort=False)
    for _, sub in groups:
        valid = sub["p"].dropna()
        if len(valid):
            table.loc[valid.index, "p_holm"] = multipletests(valid, method="holm")[1]
    return table


def _market_fit(training: pd.DataFrame) -> tuple[float, float, int]:
    clean = training.dropna(subset=["ret", "mkt_ret"])
    if len(clean) < 30:
        raise ValueError("Too few observations in a market-model estimation window")
    x = np.column_stack([np.ones(len(clean)), clean["mkt_ret"].to_numpy()])
    beta = np.linalg.lstsq(x, clean["ret"].to_numpy(), rcond=None)[0]
    return float(beta[0]), float(beta[1]), len(clean)


def _ar(data: pd.DataFrame, alpha: float, beta: float) -> pd.Series:
    return data["ret"] - alpha - beta * data["mkt_ret"]


def event_study(discovery: pd.DataFrame, confirm: pd.DataFrame):
    """Estimate each event's 221-day market models before computing CARs."""
    combined = pd.concat([discovery, confirm], ignore_index=True)
    if combined.duplicated(["stock_code", "date"]).any():
        raise ValueError("Duplicate firm-date observations")
    portfolios, firms = [], []
    for event_string in EVENTS:
        event = pd.Timestamp(event_string)
        estimation_ars: dict[str, pd.Series] = {}
        event_ars: dict[str, pd.Series] = {}
        fit_metadata = {}
        for ticker, raw in combined.groupby("stock_code", sort=True):
            d = raw.sort_values("date").reset_index(drop=True)
            pos = int(d["date"].searchsorted(event, side="left"))
            if pos < 250 or pos + 5 >= len(d):
                raise ValueError(f"Incomplete event window for {ticker}")
            estimation = d.iloc[pos - 250:pos - 29].copy()
            alpha, beta, n = _market_fit(estimation)
            if n != 221:
                raise ValueError(f"Incomplete estimation returns: {ticker}, {event_string}")
            estimation_ars[ticker] = pd.Series(
                _ar(estimation, alpha, beta).to_numpy(), index=estimation["date"])
            around = d.iloc[pos - 1:pos + 6].copy()
            if around[["ret", "mkt_ret"]].isna().any().any():
                raise ValueError(f"Missing event return: {ticker}, {event_string}")
            event_ars[ticker] = pd.Series(_ar(around, alpha, beta).to_numpy(), index=range(-1, 6))
            fit_metadata[ticker] = {
                "alpha": alpha, "beta": beta, "n_est": n,
                "event_trading_day": d.loc[pos, "date"],
                "est_start": estimation["date"].iloc[0],
                "est_end": estimation["date"].iloc[-1],
                "name": d["name"].iloc[0],
            }
        matrix = pd.DataFrame(estimation_ars)
        if matrix.isna().any().any():
            raise ValueError("Estimation calendars differ across firms")
        portfolio_ar = matrix.mean(axis=1)
        sigma = float(portfolio_ar.std(ddof=1))
        dfree = len(portfolio_ar) - 1
        for lo, hi in WINDOWS:
            length = hi - lo + 1
            cars = pd.Series({ticker: ar.loc[lo:hi].sum() for ticker, ar in event_ars.items()})
            car = float(cars.mean())
            se = sigma * np.sqrt(length)
            statistic = car / se
            cross_se = float(cars.std(ddof=1) / np.sqrt(len(cars)))
            portfolios.append({
                "hypothesis": "H2a/H5a", "event_date": event_string,
                "window": f"[{lo},{hi}]", "window_start": lo, "window_end": hi,
                "coef": car, "se": se, "t": statistic,
                "p": float(2 * st.t.sf(abs(statistic), dfree)),
                "df": dfree, "n_est": len(portfolio_ar), "n_firms": len(cars),
                "L": length, "sigma_portfolio": sigma,
                "cross_section_se": cross_se,
                "cross_section_p": float(2 * st.t.sf(abs(car / cross_se), len(cars) - 1)),
            })
            for ticker, firm_car in cars.items():
                firm_sigma = float(matrix[ticker].std(ddof=1))
                firm_se = firm_sigma * np.sqrt(length)
                firms.append({
                    "hypothesis": "H2a_aux", "event_date": event_string,
                    "window": f"[{lo},{hi}]", "stock_code": ticker,
                    "coef": float(firm_car), "se": firm_se,
                    "t": float(firm_car / firm_se),
                    "p": float(2 * st.t.sf(abs(firm_car / firm_se), dfree)),
                    **fit_metadata[ticker],
                })
    return _holm(pd.DataFrame(portfolios)), pd.DataFrame(firms)


def daily_ar(discovery: pd.DataFrame, confirm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use the preceding two years separately for discovery and confirmation."""
    result, discovery_result, market_models = [], [], []
    for ticker, disc in discovery.groupby("stock_code", sort=True):
        a, b, n_est = _market_fit(disc[disc["date"].between("2021-01-01", "2022-12-31")])
        market_models.append({"stock_code": ticker, "alpha": a, "beta": b, "n_est": n_est})
        conf = confirm[confirm["stock_code"].eq(ticker)].copy()
        conf["AR"] = _ar(conf, a, b)
        result.append(conf)
        a0, b0, _ = _market_fit(disc[disc["date"].between("2019-01-01", "2020-12-31")])
        d0 = disc[disc["date"].between("2021-01-01", "2022-12-31")].copy()
        d0["AR"] = _ar(d0, a0, b0)
        discovery_result.append(d0)
    return (pd.concat(result, ignore_index=True), pd.concat(discovery_result, ignore_index=True),
            pd.DataFrame(market_models))


def _permutation_p(d: pd.DataFrame, observed: float, modifier: str | None,
                   n_permutations: int = N_PERM) -> float:
    """Date shuffles using sufficient statistics, preserving firm composition."""
    v = d[["date", "AR", "z"]].copy()
    v["q"] = d[modifier].to_numpy() if modifier else 0.0
    v["q2"] = v["q"] ** 2
    v["yq"] = v["AR"] * v["q"]
    byday = v.groupby("date", sort=True).agg(
        n=("AR", "size"), y=("AR", "sum"), z=("z", "first"),
        q=("q", "sum"), q2=("q2", "sum"), yq=("yq", "sum"))
    n, y, z, q, q2, yq = (byday[c].to_numpy(dtype=float) for c in ("n", "y", "z", "q", "q2", "yq"))
    nsum, qsum, q2sum = n.sum(), q.sum(), q2.sum()
    ysum, yqsum = y.sum(), yq.sum()
    rng = np.random.default_rng(SEED)
    exceed = 0
    for _ in range(n_permutations):
        zp = rng.permutation(z)
        z2 = zp * zp
        nz, nz2 = n @ zp, n @ z2
        if modifier:
            qz, qz2, q2z, q2z2 = q @ zp, q @ z2, q2 @ zp, q2 @ z2
            xx = np.array([[nsum, nz, qsum, qz], [nz, nz2, qz, qz2],
                           [qsum, qz, q2sum, q2z], [qz, qz2, q2z, q2z2]])
            xy = np.array([ysum, y @ zp, yqsum, yq @ zp])
            permuted = np.linalg.lstsq(xx, xy, rcond=None)[0][3]
        else:
            permuted = (y @ zp - nz * ysum / nsum) / (nz2 - nz * nz / nsum)
        exceed += abs(permuted) >= abs(observed)
    return float((exceed + 1) / (n_permutations + 1))


def fit_regression(data: pd.DataFrame, variable: str, modifier: str | None = None,
                   *, permutations: bool = True) -> dict:
    needed = ["date", "AR", variable] + ([modifier] if modifier else [])
    d = data[needed].dropna().copy().rename(columns={variable: "z"})
    if d.empty or d["date"].nunique() < 2:
        raise ValueError("Insufficient complete dates in firm regression")
    design = pd.DataFrame({"const": 1.0, "z": d["z"]}, index=d.index)
    if modifier:
        design["q"] = d[modifier]
        design["zq"] = d["z"] * d[modifier]
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError(f"Rank deficient firm regression: {variable}, {modifier}")
    fit = sm.OLS(d["AR"], design).fit(
        cov_type="cluster", cov_kwds={"groups": d["date"], "use_correction": True,
                                      "df_correction": True}, use_t=False)
    term = "zq" if modifier else "z"
    coef, se, p = (float(x[term]) for x in (fit.params, fit.bse, fit.pvalues))
    row = {
        "variable": variable, "modifier": modifier or "", "term": term,
        "coef": coef, "se": se, "t": float(fit.tvalues[term]), "p": p,
        "ci95_lo": coef - st.norm.ppf(.975) * se,
        "ci95_hi": coef + st.norm.ppf(.975) * se,
        "nobs": int(fit.nobs), "n_dates": d["date"].nunique(),
        "intercept": float(fit.params["const"]),
        "b_main": float(fit.params["z"]), "se_main": float(fit.bse["z"]),
        "p_main": float(fit.pvalues["z"]),
        "c_modifier": float(fit.params["q"]) if modifier else np.nan,
        "p_perm": _permutation_p(d, coef, modifier) if permutations else np.nan,
        "n_perm": N_PERM if permutations else 0,
        "se_rule": "date_cluster_correction_normal",
    }
    return row


def _signal_frame(signals: pd.DataFrame | pd.DatetimeIndex, dates: pd.Series) -> pd.DataFrame:
    calendar = pd.DataFrame({"date": pd.date_range(dates.min(), dates.max(), freq="D")})
    if isinstance(signals, pd.DatetimeIndex):
        calendar["S"] = calendar["date"].isin(signals).astype(float)
        calendar["A"] = 0.0
        return calendar
    s = signals.copy()
    s["date"] = pd.to_datetime(s["date"])
    if {"S", "A"}.issubset(s.columns):
        return calendar.merge(s[["date", "S", "A"]], how="left", on="date", validate="one_to_one").fillna({"S": 0.0, "A": 0.0})
    regular = s["release_type"].eq("regular_briefing") & s["contains_seafood_test"].eq("Y")
    if "source" in s:
        regular &= s["source"].ne("missing")
    calendar["S"] = calendar["date"].isin(s.loc[regular, "date"]).astype(float)
    adhoc = s.loc[s["release_type"].eq("adhoc_release"), "date"]
    calendar["A"] = 0.0
    for day in adhoc.dropna():
        calendar.loc[calendar["date"].between(day, day + pd.Timedelta(days=6)), "A"] = 1.0
    return calendar


def h3_regressions(ar_panel: pd.DataFrame, signals: pd.DataFrame | pd.DatetimeIndex) -> pd.DataFrame:
    signal = _signal_frame(signals, ar_panel["date"])
    d = ar_panel.merge(signal, on="date", how="left", validate="many_to_one")
    rows = []
    cases = [("primary", d, "S"),
             ("weekly_only", d[d["date"].ge("2024-05-22")], "S")]
    if d["A"].any():
        cases.append(("adhoc_7day", d, "A"))
    for specification, sub, modifier in cases:
        for variable in VARIABLES:
            rows.append({"hypothesis": "H3_firm", "specification": specification,
                         **fit_regression(sub, variable, modifier, permutations=False)})
    return _holm(pd.DataFrame(rows), "specification")


def run(signals: pd.DataFrame | pd.DatetimeIndex | None = None) -> dict[str, pd.DataFrame]:
    """Calculate all firm statistics; optional H3 input is supplied by caller."""
    verify_confirm_hash()
    discovery = load("panel_firm")
    confirm = load_confirm("panel_firm")
    for frame in (discovery, confirm):
        frame["date"] = pd.to_datetime(frame["date"])
    portfolio, event_firms = event_study(discovery, confirm)
    ar, ar_discovery, market_models = daily_ar(discovery, confirm)
    attention = attention_features()
    ar = ar.merge(attention[["date", *VARIABLES]], on="date", how="left", validate="many_to_one")
    h2b = _holm(pd.DataFrame([{"hypothesis": "H2b", **fit_regression(ar, z)} for z in VARIABLES]))
    h2c = _holm(pd.DataFrame([
        {"hypothesis": "H2c", **fit_regression(ar, z, share)}
        for share in SHARES for z in VARIABLES]), "modifier")
    outside = ar.loc[~in_event_window(ar["date"])].copy()
    h5b = _holm(pd.DataFrame([{"hypothesis": "H5b", **fit_regression(outside, z)} for z in VARIABLES]))

    chars = load("firm_chars_fy2021", columns=["stock_code", "log_assets"])
    if chars["stock_code"].duplicated().any():
        raise ValueError("Duplicate FY2021 firm characteristics")
    repeated_assets = ar_discovery.dropna(subset=["AR"]).merge(chars, on="stock_code", how="left", validate="many_to_one")
    if repeated_assets["log_assets"].isna().any():
        raise ValueError("Missing log assets in discovery AR rows")
    mean = float(repeated_assets["log_assets"].mean())
    sd = float(repeated_assets["log_assets"].std(ddof=1))
    ar = ar.merge(chars, on="stock_code", how="left", validate="many_to_one")
    ar["la"] = (ar["log_assets"] - mean) / sd
    h6 = pd.DataFrame([{
        "hypothesis": "H6", "exploratory": True,
        **fit_regression(ar, "abn_news_cum7", "la"),
        "log_assets_disc_mean": mean, "log_assets_disc_sd": sd,
        "log_assets_disc_n": len(repeated_assets),
    }])
    h6["p_holm"] = h6["p"]
    h3 = h3_regressions(ar, signals) if signals is not None else pd.DataFrame(
        columns=["hypothesis", "specification", "variable", "modifier", "coef", "se", "p", "p_holm"])
    tables = {"h2a_portfolio": portfolio, "h2a_firms": event_firms,
              "h2b": h2b, "h2c": h2c, "h5b": h5b, "h6": h6, "h3_firm": h3}
    OUT.mkdir(parents=True, exist_ok=True)
    for number, (name, table) in enumerate(tables.items(), start=25):
        table.to_csv(OUT / f"T{number}_{name}.csv", index=False, encoding="utf-8-sig")
    market_models.to_csv(OUT / "T27_market_model_2021_2022.csv", index=False, encoding="utf-8-sig")
    tables["market_models"] = market_models
    return tables


if __name__ == "__main__":
    output = run()
    for name, table in output.items():
        print(name, len(table))
