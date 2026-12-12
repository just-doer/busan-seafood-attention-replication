"""Reconcile observed changes in gross auction value to price and quantity.

Run: python -m src.codex_revision.policy_accounting
Contributions are accounting identities for matched series and months.
"""
import pandas as pd

from .policy_totals import KEY, OUT, PERIODS
from .r1 import check_hashes
from src.loader import load, load_confirm


def annual_cells():
    fields = ["date", "sample", *KEY, "main_set", "sales", "kg"]
    data = pd.concat([reader("panel_species_daily", columns=fields)
                      for reader in (load, load_confirm)], ignore_index=True)
    data = data.loc[data.main_set.eq("Y")]
    for year in range(2019, 2026):
        selected = data.loc[data.date.dt.year.eq(year)].copy()
        selected["month"] = selected.date.dt.month
        cells = selected.groupby([*KEY, "month"])[["sales", "kg"]].sum()
        if len(cells) != 116 * 12 or not cells.gt(0).all().all():
            raise ValueError("Incomplete series-month or nonpositive amount")
        cells["unit_value"] = cells.sales / cells.kg
        yield year, cells


def compare_months(previous, current, year):
    cells = previous.add_suffix("_base").join(
        current.add_suffix("_now"), how="outer", validate="1:1").reset_index()
    if cells.isna().any().any():
        raise ValueError("Unmatched series between years")
    cells["year"] = year
    cells["delta_krw"] = cells.sales_now - cells.sales_base
    cells["unit_value_part_krw"] = ((cells.unit_value_now - cells.unit_value_base)
                                    * (cells.kg_now + cells.kg_base) / 2)
    cells["quantity_part_krw"] = ((cells.kg_now - cells.kg_base)
                                  * (cells.unit_value_now + cells.unit_value_base) / 2)
    residual = cells.delta_krw - cells.unit_value_part_krw - cells.quantity_part_krw
    if residual.abs().max() > .001:
        raise ArithmeticError("Midpoint decomposition failed")
    summaries = []
    for start, end in PERIODS:
        sub = cells[cells.month.between(start, end)]
        changes = sub.groupby(KEY).delta_krw.sum()
        base = int(sub.sales_base.sum())
        value = int(sub.sales_now.sum())
        price = sub.unit_value_part_krw.sum()
        qty = sub.quantity_part_krw.sum()
        # At midpoint prices, hold prior species-condition-month shares fixed
        # and scale every cell by the period's change in total kilograms.
        scale_ratio = sub.kg_now.sum() / sub.kg_base.sum()
        midpoint = (sub.unit_value_now + sub.unit_value_base) / 2
        scale = ((scale_ratio - 1) * sub.kg_base * midpoint).sum()
        mix = ((sub.kg_now - scale_ratio * sub.kg_base) * midpoint).sum()
        groups = sub.groupby("month")
        monthly_ratio = groups.kg_now.transform("sum") / groups.kg_base.transform("sum")
        timing = ((monthly_ratio - scale_ratio) * sub.kg_base * midpoint).sum()
        within = ((sub.kg_now - monthly_ratio * sub.kg_base) * midpoint).sum()
        # Reverse the order: change product shares at prior monthly tonnages.
        reverse = ((sub.kg_now / monthly_ratio - sub.kg_base) * midpoint).sum()
        if max(abs(scale + mix - qty), abs(timing + within - mix),
               abs(price + qty - value + base)) > .001:
            raise ArithmeticError("Scale and composition do not reconcile")
        summaries.append(dict(
            period=f"{year}-{start:02d}..{end:02d}", krw_base=base, krw_now=value,
            change_krw=value-base, unit_value_part_krw=price, quantity_part_krw=qty,
            change_pct=100*(value-base)/base, unit_value_pp=100*price/base,
            quantity_pp=100*qty/base, n_lower=int((changes < 0).sum()),
            n_higher=int((changes > 0).sum()), n_series=len(changes),
            weight_kg_change_pct=100*(scale_ratio-1), scale_pp=100*scale/base,
            composition_pp=100*mix/base, scale_krw=scale, composition_krw=mix,
            month_timing_krw=timing, within_month_krw=within,
            month_timing_pp=100*timing/base, within_month_pp=100*within/base,
            within_month_reverse_pp=100*reverse/base,
        ))
    return cells, pd.DataFrame(summaries)


def main():
    before = check_hashes()
    annual = dict(annual_cells())
    details, summaries = zip(*(compare_months(annual[y-1], annual[y], y)
                               for y in range(2020, 2026)))
    history = pd.concat(summaries, ignore_index=True)
    periods = history.loc[history.period.str.startswith("2023-")].copy()
    cells = pd.concat(details, ignore_index=True)
    if before != check_hashes():
        raise ValueError("Confirmation hashes changed")
    OUT.mkdir(exist_ok=True, parents=True)
    for name, table in [("accounting_cells", cells), ("accounting_periods", periods),
                        ("accounting_history", history)]:
        table.insert(0, "analysis_status", "Post hoc descriptive accounting")
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(periods.to_string(index=False))


if __name__ == "__main__":
    main()
