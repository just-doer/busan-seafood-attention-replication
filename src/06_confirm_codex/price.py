"""Independent H1/H4/H3-price replication from registered text specifications.

Specification sources: research_design.md, hypotheses_H4plus.md at 17dff1c,
and deviations.md at b43ddd5. No implementation from src/06_confirm is used.
All panel inputs are read through the hash-checking public loader.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

from src.loader import load_confirm


SERIES = ("abn_search", "abn_news")
LAGS = {s: [f"{s}_l{k}" for k in range(8)] for s in SERIES}
ATTENTION = [c for s in SERIES for c in LAGS[s]]
BOUND = 0.005


def _common():
    return importlib.import_module("src.06_confirm_codex.common")


def build_price(attention: pd.DataFrame | None = None) -> pd.DataFrame:
    """Outcome differences are constructed inside the confirmation sample."""
    p = load_confirm(
        "panel_species_daily",
        columns=["date", "sample", "species_code", "state_code", "main_set", "kg", "price_kg"],
    )
    p = p.loc[p.main_set.eq("Y")].copy()
    p["date"] = pd.to_datetime(p.date)
    p["entity"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    p = p.sort_values(["entity", "date"]).reset_index(drop=True)
    assert not p.duplicated(["entity", "date"]).any()
    if not (np.isfinite(p.price_kg) & p.price_kg.gt(0) & np.isfinite(p.kg) & p.kg.gt(0)).all():
        raise ValueError("Price and volume must be positive and finite before log differences")
    p["log_price"] = np.log(p.price_kg)
    p["log_volume"] = np.log(p.kg)
    grouped = p.groupby("entity", sort=False)
    p["gap_days"] = grouped.date.diff().dt.days
    p["dlogp"] = grouped.log_price.diff()
    p["vol_shock"] = p.log_volume - grouped.log_volume.transform("mean")
    p = p.loc[p.gap_days.between(1, 7)].copy()
    a = _common().attention_features() if attention is None else attention.copy()
    a["date"] = pd.to_datetime(a.date)
    p = p.merge(a[["date"] + ATTENTION], on="date", how="left", validate="many_to_one")
    return p


def _fit(frame: pd.DataFrame, trust: bool = False):
    d = frame.copy()
    explanatory = ATTENTION + ["vol_shock"]
    interest = ATTENTION.copy()
    if trust:
        explanatory.append("trust")
        for name in ATTENTION:
            interaction = name + "_trust"
            d[interaction] = d[name] * d.trust
            explanatory.append(interaction)
            interest.append(interaction)
    d = d.dropna(subset=["dlogp"] + explanatory).sort_values(["entity", "date"])
    d = d.set_index(["entity", "date"])
    dates = d.index.get_level_values("date")
    x = d[explanatory].astype(float).copy()
    x.insert(0, "const", 1.0)
    controls = pd.DataFrame({"month": dates.month, "weekday": dates.dayofweek}, index=d.index)
    for name in ("month", "weekday"):
        dummy = pd.get_dummies(controls[name], prefix=name, drop_first=True, dtype=float)
        x = pd.concat([x, dummy], axis=1)
    model = PanelOLS(d.dlogp, x, entity_effects=True, drop_absorbed=True)
    fit = model.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    missing_interest = set(interest) - set(fit.params.index)
    if missing_interest:
        raise ValueError(f"Attention coefficients were absorbed: {sorted(missing_interest)}")
    entities = d.index.get_level_values("entity").nunique()
    ndates = dates.nunique()
    meta = {
        "nobs": len(d), "n_entities": entities, "n_dates": ndates,
        "df": min(entities, ndates) - 1,
        "dropped_collinear": "|".join(c for c in x if c not in fit.params.index),
    }
    return fit, meta


def _estimate(fit, meta: dict, names: list[str]) -> dict:
    beta = float(fit.params.loc[names].sum())
    variance = float(fit.cov.loc[names, names].to_numpy().sum())
    if variance < -1e-12:
        raise ValueError(f"Negative clustered contrast variance: {variance}")
    se = float(np.sqrt(max(variance, 0.0)))
    statistic = beta / se if se > 0 else float("nan")
    df = meta["df"]
    p = float(2 * student_t.sf(abs(statistic), df))
    q90, q95 = student_t.ppf([0.95, 0.975], df)
    return {
        "coef": beta, "se": se, "t": statistic, "p": p,
        "ci90_low": beta - q90 * se, "ci90_high": beta + q90 * se,
        "ci95_low": beta - q95 * se, "ci95_high": beta + q95 * se,
        **meta,
    }


def _rows(fit, meta: dict, hypothesis: str, model: str, suffix: str = "", effect: str = "base"):
    rows = []
    for series in SERIES:
        terms = [name + suffix for name in LAGS[series]]
        for k, name in enumerate(terms):
            rows.append({"hypothesis": hypothesis, "model": model, "series": series,
                         "term": f"lag{k}", "effect_type": effect,
                         **_estimate(fit, meta, [name])})
        rows.append({"hypothesis": hypothesis, "model": model, "series": series,
                     "term": "sum_l0_l7", "effect_type": effect,
                     **_estimate(fit, meta, terms)})
    return pd.DataFrame(rows)


def _holm_sums(table: pd.DataFrame, effect: str = "base") -> pd.DataFrame:
    t = table.copy()
    select = t.term.eq("sum_l0_l7") & t.effect_type.eq(effect)
    t["p_holm"] = np.nan
    t.loc[select, "p_holm"] = multipletests(t.loc[select, "p"], method="holm")[1]
    return t


def _tost(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    t["equivalence_bound"] = BOUND
    t["t_lower"] = (t.coef + BOUND) / t.se
    t["t_upper"] = (t.coef - BOUND) / t.se
    t["p_lower"] = student_t.sf(t.t_lower, t.df)
    t["p_upper"] = student_t.cdf(t.t_upper, t.df)
    t["p_tost"] = t[["p_lower", "p_upper"]].max(axis=1)
    t["equivalent"] = t.p_tost.lt(0.05)
    t["ci90_outside_bound"] = t.ci90_low.gt(BOUND) | t.ci90_high.lt(-BOUND)
    t["min_equivalence_bound"] = t[["ci90_low", "ci90_high"]].abs().max(axis=1)
    t["ci95_contains_zero"] = t.ci95_low.le(0) & t.ci95_high.ge(0)
    primary = t.loc[t.term.eq("sum_l0_l7")]
    if primary.equivalent.all():
        verdict = "지지"
    elif primary.ci90_outside_bound.any():
        verdict = "기각(효과 있음)"
    else:
        verdict = "지지 안 됨(정밀도 부족)"
    t["verdict"] = verdict
    return t


def run(signals=None) -> dict[str, pd.DataFrame]:
    """Return primary price tables; trust dates are supplied only when authorized."""
    p = build_price()
    fit, meta = _fit(p)
    h1 = _holm_sums(_rows(fit, meta, "H1", "full"))
    primary = h1[h1.term.eq("sum_l0_l7")]
    support = (primary.coef.lt(0) & primary.p_holm.lt(0.05)).any()
    h1["verdict"] = "지지" if support else "지지 안 됨"

    outside = p.loc[~_common().in_event_window(p.date)].copy()
    fit4, meta4 = _fit(outside)
    h4 = _tost(_rows(fit4, meta4, "H4", "outside_event_windows"))
    tables = {"T21_H1": h1, "T22_H4_TOST": h4}

    if signals is not None:
        p["trust"] = p.date.isin(pd.DatetimeIndex(signals)).astype(float)
        fit3, meta3 = _fit(p, trust=True)
        base = _rows(fit3, meta3, "H3-price", "full", effect="base")
        interaction = _rows(fit3, meta3, "H3-price", "full", suffix="_trust", effect="interaction")
        h3 = _holm_sums(pd.concat([base, interaction], ignore_index=True), effect="interaction")
        bp = h3[h3.term.eq("sum_l0_l7") & h3.effect_type.eq("base")].set_index("series")
        ip = h3[h3.term.eq("sum_l0_l7") & h3.effect_type.eq("interaction")].set_index("series")
        support3 = (ip.coef.gt(0) & ip.p_holm.lt(0.05) & bp.coef.lt(0)).any()
        h3["verdict"] = "지지" if support3 else "지지 안 됨"
        tables["T23_H3_price"] = h3
    return tables


def save(tables: dict[str, pd.DataFrame]) -> None:
    output = Path(__file__).resolve().parents[2] / "output" / "confirm_codex"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    results = run()
    save(results)
    for name, table in results.items():
        print(name)
        print(table.loc[table.term.eq("sum_l0_l7")].to_string(index=False))
