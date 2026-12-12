"""Post hoc submission checks for BEJEAP (Table B6, Table 8 rows 12-16, Table 9 Panel B).

Run from repository root:
    python -m src.codex_revision.policy_submission_checks

Verifies confirmation hashes before and after execution. Confirmatory verdicts H1-H6 are unchanged.
"""
from pathlib import Path
import importlib
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import t as student_t

from src.loader import load, load_confirm
from .r1 import SERIES, check_hashes
from .review2_price import design

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision/policy"


def run_table_b6():
    cells = pd.read_csv(OUT / "accounting_cells.csv", dtype={"species_code": str, "state_code": str})
    sub = cells[(cells["year"] == 2023) & (cells["month"].between(9, 12))].copy()
    disc_sp = load("panel_species_daily", columns=["species_code", "species_name", "state_code", "state_name", "main_set"])
    disc_sp = disc_sp[disc_sp["main_set"] == "Y"].drop_duplicates(["species_code", "state_code"])
    sub = sub.merge(disc_sp[["species_code", "species_name", "state_code", "state_name"]], on=["species_code", "state_code"], how="left")
    sub["midpoint_uv"] = (sub["unit_value_now"] + sub["unit_value_base"]) / 2.0
    sub["monthly_ratio"] = sub.groupby("month")["kg_now"].transform("sum") / sub.groupby("month")["kg_base"].transform("sum")
    sub["within_mix_krw"] = (sub["kg_now"] - sub["monthly_ratio"] * sub["kg_base"]) * sub["midpoint_uv"]

    base_total_krw = sub["sales_base"].sum()
    base_total_kg = sub["kg_base"].sum()
    now_total_kg = sub["kg_now"].sum()

    by_series = sub.groupby(["species_code", "species_name", "state_code", "state_name"], as_index=False).agg(
        kg_2022=("kg_base", "sum"),
        kg_2023=("kg_now", "sum"),
        sales_2022=("sales_base", "sum"),
        sales_2023=("sales_now", "sum"),
        mix_krw=("within_mix_krw", "sum"),
    )
    by_series["share_2022_pct"] = 100.0 * by_series["kg_2022"] / base_total_kg
    by_series["share_2023_pct"] = 100.0 * by_series["kg_2023"] / now_total_kg
    by_series["mean_uv_krw"] = ((by_series["sales_2022"] / by_series["kg_2022"]) + (by_series["sales_2023"] / by_series["kg_2023"])) / 2.0
    by_series["mix_bn"] = by_series["mix_krw"] / 1e9
    by_series["mix_pp"] = 100.0 * by_series["mix_krw"] / base_total_krw
    return by_series.sort_values("mix_krw")


def run_h4_checks():
    y, x, _ = design()
    g = y.index.get_level_values("entity")
    sp_cols = ["date", "sample", "species_code", "state_code", "main_set", "kg", "sales"]
    sp_disc = load("panel_species_daily", columns=sp_cols)
    sp_conf = load_confirm("panel_species_daily", columns=sp_cols)
    sp_all = pd.concat([sp_disc, sp_conf], ignore_index=True)
    sp_all = sp_all[sp_all["main_set"] == "Y"].copy()
    sp_all["entity"] = sp_all["species_code"] + "_" + sp_all["state_code"]
    sp_all = sp_all.sort_values(["entity", "date"])
    sp_all["gap_days"] = sp_all.groupby("entity")["date"].diff().dt.days
    sp_all["dlog_kg"] = np.log(sp_all["kg"]) - np.log(sp_all.groupby("entity")["kg"].shift(1))

    sp_idx = sp_all.set_index(["entity", "date"])
    gap_s = sp_idx["gap_days"].reindex(y.index)
    dlog_kg_s = sp_idx["dlog_kg"].reindex(y.index)

    disc_main = sp_disc[sp_disc["main_set"] == "Y"].copy()
    disc_main["entity"] = disc_main["species_code"] + "_" + disc_main["state_code"]
    rec_weights = disc_main.groupby("entity")["sales"].mean()
    w_rec = pd.Series(g.map(rec_weights), index=y.index)

    def _fit(label, y_in, x_in, weights_in=None):
        fit = PanelOLS(y_in, x_in, weights=weights_in, entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True, cluster_time=True
        )
        df = min(y_in.index.get_level_values("entity").nunique(), y_in.index.get_level_values("date").nunique()) - 1
        row = {"spec": label, "n_obs": fit.nobs, "df": df}
        for name in SERIES:
            cols = [f"{name}_{k}" for k in range(8)]
            b = fit.params.loc[cols].sum()
            se = np.sqrt(fit.cov.loc[cols, cols].to_numpy().sum())
            rad = student_t.ppf(0.95, df) * se
            p_eq = student_t.sf((0.005 - abs(b)) / se, df)
            row.update({f"{name}_b": b, f"{name}_lo": b - rad, f"{name}_hi": b + rad, f"{name}_ptost": p_eq, f"{name}_pass": p_eq < 0.05})
        return row

    gap_dum = pd.get_dummies(gap_s.astype(int), prefix="gap", drop_first=True, dtype=float)
    mask_g1 = gap_s == 1
    return pd.DataFrame([
        _fit("Baseline (check)", y, x),
        _fit("Omit volume control V", y, x.drop(columns=["vol_shock"])),
        _fit("Replace V with dlog weight", y, x.drop(columns=["vol_shock"]).assign(dlog_kg=dlog_kg_s)),
        _fit("Series weighted by mean daily receipts", y, x, weights_in=w_rec),
        _fit("Consecutive-day trades only (gap = 1)", y.loc[mask_g1], x.loc[mask_g1]),
        _fit("Add trade-gap length fixed effects", y, pd.concat([x, gap_dum], axis=1)),
    ])


def main():
    before = check_hashes()
    OUT.mkdir(parents=True, exist_ok=True)
    run_table_b6().to_csv(OUT / "table_b6_species_mix.csv", index=False, encoding="utf-8-sig")
    run_h4_checks().to_csv(OUT / "h4_additional_sensitivity.csv", index=False)
    if check_hashes() != before:
        raise RuntimeError("Confirmation hashes changed")
    print("Saved table_b6_species_mix.csv and h4_additional_sensitivity.csv")


if __name__ == "__main__":
    main()
