"""Compare independently calculated statistics with the authorized result tables.

Reference CSV values never enter an estimator. Difference = Codex minus Claude.
The five exported columns follow the user's requested schema. Metric labels mark
primary decision statistics (주) and additional diagnostics (보조).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ALPHA, ROOT, holm


def one(frame: pd.DataFrame, **keys) -> pd.Series:
    selected = pd.Series(True, index=frame.index)
    for column, value in keys.items():
        selected &= frame[column].eq(value)
    result = frame.loc[selected]
    if len(result) != 1:
        raise ValueError(f"Expected one result for {keys}; found {len(result)}")
    return result.iloc[0]


def decide(price: dict, firm: dict) -> pd.DataFrame:
    h1 = price["T21_H1"].query("term == 'sum_l0_l7'")
    h4 = price["T22_H4_TOST"].query("term == 'sum_l0_l7'")
    p3 = price["T23_H3_price"].query("term == 'sum_l0_l7'")
    p3b = p3.query("effect_type == 'base'").set_index("series")
    p3i = p3.query("effect_type == 'interaction'").set_index("series")
    car, h2b, h2c = firm["h2a_portfolio"], firm["h2b"], firm["h2c"]
    coastal = h2c.loc[h2c.modifier.eq("sh_coastal")]
    f3 = firm["h3_firm"].loc[firm["h3_firm"].specification.eq("primary")]
    if len(f3) != 6:
        raise ValueError("All six primary H3 firm regressions are required")
    down = bool(((car.coef < 0) & (car.p_holm < ALPHA)).any()
                or ((h2b.coef < 0) & (h2b.p_holm < ALPHA)).any())
    exposure = bool(((coastal.coef < 0) & (coastal.p_holm < ALPHA)).any())
    price_trust = bool(((p3i.coef > 0) & (p3i.p_holm < ALPHA) & (p3b.coef < 0)).any())
    firm_trust = bool(((f3.coef > 0) & (f3.p_holm < ALPHA) & (f3.b_main < 0)).any())
    event_effect = bool((car.p < ALPHA).all())  # H5a uses four unadjusted p-values.
    outside_null = bool((firm["h5b"].p_holm >= ALPHA).all())
    h6 = firm["h6"].iloc[0]
    rows = [
        ("H1", "지지" if ((h1.coef < 0) & (h1.p_holm < ALPHA)).any() else "지지 안 됨"),
        ("H2", "지지" if down and exposure else
         "지지 안 됨 (부분: ①만)" if down else
         "지지 안 됨 (부분: ②만)" if exposure else "지지 안 됨"),
        ("H3", "지지" if price_trust and firm_trust else
         "지지 안 됨 (부분)" if price_trust or firm_trust else "지지 안 됨"),
        ("H4", "지지" if (h4.p_tost < ALPHA).all() else
         "기각(효과 있음)" if h4.ci90_outside_bound.any() else "지지 안 됨(정밀도 부족)"),
        ("H5", "지지" if event_effect and outside_null else
         "지지 안 됨 (부분: 사건 CAR만)" if event_effect else
         "지지 안 됨 (부분: 창 밖 무관계만)" if outside_null else "지지 안 됨"),
        ("H6", "지지" if h6.coef > 0 and h6.p < ALPHA else "지지 안 됨"),
    ]
    return pd.DataFrame(rows, columns=["hypothesis", "verdict"])


def build(price: dict, firm: dict, verdicts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    refs = ROOT / "output" / "confirm"
    table_names = {
        "T21": "T21_H1_price_fe.csv", "T22": "T22_H4_tost.csv",
        "T23": "T23_H3_price_trust_interaction.csv",
        "T25": "T25_event_study_portfolio_CAR.csv", "T26": "T26_event_study_firm_CAR.csv",
        "T26b": "T26b_event_study_market_model.csv", "T27": "T27_market_model_2021_2022.csv",
        "T28": "T28_firm_attention_main.csv", "T29": "T29_firm_attention_x_share.csv",
        "T30": "T30_H3_firm_trust_interaction.csv", "T31": "T31_H6_attention_x_logassets.csv",
        "T32": "T32_verdicts.csv",
    }
    reference = {k: pd.read_csv(refs / f, dtype={"stock_code": str}) for k, f in table_names.items()}
    records, primary_flags = [], []

    def add(hypothesis, metric, reference_value, codex_value, *, primary=True):
        numeric = isinstance(reference_value, (int, float, bool, np.number, np.bool_))
        numeric &= isinstance(codex_value, (int, float, bool, np.number, np.bool_))
        if numeric:
            if not np.isfinite(float(reference_value)) or not np.isfinite(float(codex_value)):
                raise ValueError(f"Missing or nonfinite comparison statistic: {metric}")
            diff = float(codex_value) - float(reference_value)
        else:
            canonical = lambda s: re.sub(r"\s+", "", str(s))
            diff = "일치" if canonical(reference_value) == canonical(codex_value) else "불일치"
        records.append({"가설": hypothesis, "지표": ("주|" if primary else "보조|") + metric,
                        "Claude Code 값": reference_value, "Codex 값": codex_value, "차이": diff})
        primary_flags.append(primary)

    # H1: the two cumulative effects are primary; individual lags diagnose p-value conventions.
    for _, c in price["T21_H1"].iterrows():
        cumulative = c.term == "sum_l0_l7"
        attention = c.series if cumulative else f"{c.series}_l{int(c.term[3:])}"
        r = one(reference["T21"], model="H1", attention=attention,
                stat="sum_l0_l7" if cumulative else "coef")
        for rc, cc in [("coef", "coef"), ("se", "se"), ("p_two_sided", "p")]:
            add("H1", f"T21|{attention}|{c.term}|{rc}", r[rc], c[cc], primary=cumulative)
        if cumulative:
            add("H1", f"T21|{attention}|p_holm", r.p_holm, c.p_holm)
            add("H1", f"T21|{attention}|n_obs", r.n_obs, c.nobs)

    # H4: all intervals are retained, with cumulative effects identified as primary.
    for _, c in price["T22_H4_TOST"].iterrows():
        r = one(reference["T22"], attention=c.series, stat=c.term)
        for rc, cc in [("coef", "coef"), ("se", "se"), ("ci90_lo", "ci90_low"),
                       ("ci90_hi", "ci90_high"), ("ci95_lo", "ci95_low"),
                       ("ci95_hi", "ci95_high"), ("p_lower", "p_lower"),
                       ("p_upper", "p_upper"), ("p_tost", "p_tost"),
                       ("bound", "equivalence_bound"), ("min_equiv_bound", "min_equivalence_bound"),
                       ("equivalent_at_5pct", "equivalent"),
                       ("beyond_bound_at_5pct", "ci90_outside_bound"), ("df_t", "df")]:
            add("H4", f"T22|{c.series}|{c.term}|{rc}", r[rc], c[cc], primary=c.term == "sum_l0_l7")

    # H3 price: only the registered primary S model determines the verdict.
    for series in ("abn_search", "abn_news"):
        r = one(reference["T23"], model="H3_main", signal="S", attention=series)
        for effect, pairs in [
            ("base", [("base_sum_S0", "coef"), ("base_se_S0", "se"), ("base_p_S0", "p")]),
            ("interaction", [("inter_sum", "coef"), ("inter_se", "se"), ("inter_p", "p"),
                             ("inter_p_holm", "p_holm")]),
        ]:
            c = one(price["T23_H3_price"], series=series, term="sum_l0_l7", effect_type=effect)
            for rc, cc in pairs:
                add("H3", f"T23|H3_main|{series}|{rc}", r[rc], c[cc])

    # Portfolio SE is derived from T25 sigma_p_daily and the registered window length.
    r25 = reference["T25"].copy()
    r25["p_holm"] = holm(r25.p_portfolio)
    for _, c in firm["h2a_portfolio"].iterrows():
        r = one(r25, event=c.event_date, window=c.window)
        for hypothesis in ("H2", "H5"):
            for rc, cc in [("car_portfolio", "coef"), ("t_portfolio", "t"),
                           ("p_portfolio", "p"), ("df", "df")]:
                add(hypothesis, f"T25|{c.event_date}|{c.window}|{rc}", r[rc], c[cc])
            add(hypothesis, f"T25|{c.event_date}|{c.window}|SE=sigma_p_daily*sqrt(L)",
                r.sigma_p_daily * np.sqrt(c.L), c.se)
        add("H2", f"T25|{c.event_date}|{c.window}|p_holm(4)", r.p_holm, c.p_holm)

    # Firm-specific CAR and event market models are supplementary diagnostics.
    for _, c in firm["h2a_firms"].iterrows():
        r = one(reference["T26"], event=c.event_date, window=c.window, stock_code=c.stock_code)
        label = f"T26|{c.event_date}|{c.window}|{c.stock_code}"
        add("H2", label + "|CAR", r.car, c.coef, primary=False)
        add("H2", label + "|SE=abs(CAR/t_firm)", abs(r.car / r.t_firm), c.se, primary=False)
    for _, c in firm["h2a_firms"].drop_duplicates(["event_date", "stock_code"]).iterrows():
        r = one(reference["T26b"], event=c.event_date, stock_code=c.stock_code)
        for metric in ("alpha", "beta", "n_est"):
            add("H2", f"T26b|{c.event_date}|{c.stock_code}|{metric}", r[metric], c[metric], primary=False)

    for _, c in firm["market_models"].iterrows():
        r = one(reference["T27"], stock_code=c.stock_code)
        for metric in ("alpha", "beta", "n_est"):
            add("H2", f"T27|{c.stock_code}|{metric}", r[metric], c[metric], primary=False)

    for hypothesis, key, sample in [("H2", "h2b", "full"), ("H5", "h5b", "outside_event_windows")]:
        for _, c in firm[key].iterrows():
            r = one(reference["T28"], sample=sample, attention=c.variable)
            for rc, cc in [("b", "coef"), ("se", "se"), ("p_cluster", "p"), ("p_holm", "p_holm")]:
                add(hypothesis, f"T28|{sample}|{c.variable}|{rc}", r[rc], c[cc])

    for _, c in firm["h2c"].iterrows():
        r = one(reference["T29"], attention=c.variable, share=c.modifier)
        primary = c.modifier == "sh_coastal"
        for rc, cc in [("b_z", "b_main"), ("d_interaction", "coef"),
                       ("se_interaction", "se"), ("p_cluster", "p")]:
            add("H2", f"T29|{c.variable}|{c.modifier}|{rc}", r[rc], c[cc], primary=primary)
        if primary:
            add("H2", f"T29|{c.variable}|sh_coastal|p_holm_coastal", r.p_holm_coastal, c.p_holm)

    r30 = reference["T30"].loc[reference["T30"].signal.str.startswith("S (")]
    for _, c in firm["h3_firm"].query("specification == 'primary'").iterrows():
        r = one(r30, attention=c.variable)
        for rc, cc in [("b_z_S0", "b_main"), ("se_b_z_S0", "se_main"), ("p_b_z_S0", "p_main"),
                       ("g_z_x_S", "coef"), ("se_g", "se"), ("p_cluster", "p"), ("p_holm", "p_holm")]:
            add("H3", f"T30|S|{c.variable}|{rc}", r[rc], c[cc])

    c = firm["h6"].iloc[0]
    r = one(reference["T31"], attention="abn_news_cum7", primary_H6=True)
    for rc, cc in [("b_z", "b_main"), ("d_z_x_logassets", "coef"), ("se", "se"), ("p_cluster", "p")]:
        add("H6", f"T31|abn_news_cum7|{rc}", r[rc], c[cc])

    r32 = reference["T32"].copy()
    r32["key"] = r32.hypothesis.str.extract(r"^(H\d+)")
    for _, c in verdicts.iterrows():
        r = one(r32, key=c.hypothesis)
        add(c.hypothesis, "T32|판정", r.verdict, c.verdict)

    frame = pd.DataFrame(records)
    if frame.duplicated(["가설", "지표"]).any():
        raise ValueError("Duplicated comparison identifiers")
    numeric_diff = pd.to_numeric(frame["차이"], errors="coerce")
    core = np.asarray(primary_flags)
    stats = {
        "comparison_rows": len(frame), "primary_rows": int(core.sum()),
        "primary_numeric_max_abs_difference": float(numeric_diff[core].abs().max()),
        "primary_numeric_differences_ge_0_001": int((numeric_diff[core].abs() >= .001).sum()),
        "all_numeric_differences_ge_0_001": int((numeric_diff.abs() >= .001).sum()),
        "verdict_mismatches": int(frame["차이"].eq("불일치").sum()),
        "reference_tables": table_names,
        "difference_definition": "Codex minus Claude Code; verdict strings compared after whitespace normalization",
        "permutation_p": "supplementary; independently computed and saved, not included in primary comparisons",
    }
    return frame, stats


def save(frame: pd.DataFrame, verdicts: pd.DataFrame) -> Path:
    destination = ROOT / "output" / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "replication_compare.csv"
    frame.to_csv(target, index=False, encoding="utf-8-sig", float_format="%.17g")
    verdicts.to_csv(ROOT / "output" / "confirm_codex" / "T32_verdicts.csv", index=False, encoding="utf-8-sig")
    return target
