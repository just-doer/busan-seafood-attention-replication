"""Review 2, items 11 and 13. Fit H4 once per weighting scheme."""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import t

from src.loader import load, load_confirm
from .r1 import SERIES, prices


def design():
    # Use the independently constructed H4 sample from the first Codex review.
    panel = prices().set_index(["entity", "date"], verify_integrity=True).sort_index()
    cols = ["date", "sample", *SERIES]
    discovery = load("attention_daily", columns=cols)
    confirm = load_confirm("attention_daily", columns=cols)
    scale = discovery[SERIES].std(ddof=1)
    daily = pd.concat([discovery, confirm]).set_index("date", verify_integrity=True)
    z = daily[SERIES].sort_index().asfreq("D").div(scale)
    # Build the lag history before restricting the target dates.
    lags = pd.concat([z.shift(i).add_suffix(f"_{i}") for i in range(8)], axis=1)
    when = panel.index.get_level_values("date")
    calendar = pd.DataFrame({"month": when.month, "weekday": when.weekday}, index=panel.index)
    x = pd.get_dummies(calendar, columns=list(calendar), drop_first=True, dtype=float)
    x = x.assign(const=1.0, vol_shock=panel.vol_shock).join(lags, on="date", validate="m:1")

    trades = load("panel_species_daily", columns=[
        "date", "sample", "species_code", "state_code", "main_set", "kg"])
    trades = trades.loc[trades.main_set.eq("Y")]
    if trades.duplicated(["species_code", "state_code", "date"]).any():
        raise ValueError("Multiple observations for a discovery trading day")
    group = trades.species_code + "_" + trades.state_code
    weights = trades.kg.groupby(group).mean()
    entities = panel.index.get_level_values("entity")
    if set(weights.index) != set(entities) or not weights.gt(0).all():
        raise ValueError("Missing or invalid series weights")
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(panel.dlogp).all():
        raise ValueError("Non-finite H4 input")
    return panel.dlogp, x, weights


def compute():
    y, x, weights = design()
    g = y.index.get_level_values("entity")
    df = min(g.nunique(), y.index.get_level_values("date").nunique()) - 1
    terms = {f"beta_{i}": [i] for i in range(8)}
    terms.update({f"sum_0_{k}": range(k + 1) for k in (1, 3, 7)})
    lag_rows, results = [], []
    for weighted in (False, True):
        spec = "weights = discovery mean daily kg" if weighted else "unweighted (= 06 H4)"
        w = pd.Series(g.map(weights), index=y.index) if weighted else None
        fit = PanelOLS(y, x, weights=w, entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True, cluster_time=True)
        covariance = fit.cov
        for attention in SERIES:
            for term, indices in terms.items():
                if weighted and term != "sum_0_7":
                    continue
                # The off-diagonal covariance terms enter every partial sum.
                columns = [f"{attention}_{i}" for i in indices]
                b = fit.params.loc[columns].sum()
                se = np.sqrt(covariance.loc[columns, columns].to_numpy().sum())
                p = 2 * t.sf(abs(b / se), df)
                if not weighted:
                    lag_rows.append(dict(attention=attention, term=term, coef=b, se=se,
                                         t=b / se, p_two_sided=p, n_obs=fit.nobs, df_t=df))
                if term == "sum_0_7":
                    radius = se * t.ppf(.95, df)
                    p_eq = t.sf((.005 - abs(b)) / se, df)
                    results.append({
                        "spec": spec, "attention": attention, "n_obs": fit.nobs,
                        "sum_beta": b, "se": se, "ci90_lo": b - radius, "ci90_hi": b + radius,
                        "p_two_sided": p, "p_tost": p_eq, "tost_pass_0.005": p_eq < .05,
                        "min_equiv_bound": abs(b) + radius, "df_t": df,
                        "weight_min_kg": weights.min(), "weight_median_kg": weights.median(),
                        "weight_max_kg": weights.max(),
                        "top5_series_weight_share": weights.nlargest(5).sum() / weights.sum(),
                    })
    return {"R7a_H4_lag_coefs": pd.DataFrame(lag_rows),
            "R7c_H4_volume_weighted": pd.DataFrame(results)}
