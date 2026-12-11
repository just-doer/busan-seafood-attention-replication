"""Shared independent inputs; empirical panels are read only through src.loader.

Specification: research_design.md, H4plus at 17dff1c, deviations at b43ddd5.
The user separately authorized inputs/trust_signals.csv for H3 in this chat.
Conventions fixed before opening the reference result tables: sample SD (ddof=1),
calendar-day attention lags, and a seven-observation calendar rolling sum.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.loader import load, load_confirm, verify_confirm_hash

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "confirm_codex"
EVENTS = (pd.Timestamp("2023-07-04"), pd.Timestamp("2023-08-24"))
SERIES = ("abn_search", "abn_news")
ALPHA = 0.05
TOST_BOUND = 0.005
SEED = 42


def verify_inputs() -> dict[str, bool]:
    verified = verify_confirm_hash()
    if len(verified) != 7 or not all(verified.values()):
        raise RuntimeError("Confirmation hash manifest must verify all seven inputs")
    return verified


@lru_cache(maxsize=1)
def attention_scales() -> dict[str, float]:
    d = load("attention_daily", columns=["date", "sample", *SERIES])
    scales = {name: float(d[name].std(ddof=1)) for name in SERIES}
    if not all(np.isfinite(v) and v > 0 for v in scales.values()):
        raise ValueError("Invalid discovery attention SD")
    return scales


def attention_features() -> pd.DataFrame:
    cols = ["date", "sample", *SERIES]
    discovery = load("attention_daily", columns=cols)
    confirm = load_confirm("attention_daily", columns=cols)
    a = pd.concat([discovery, confirm], ignore_index=True).sort_values("date")
    if a.date.duplicated().any():
        raise ValueError("Duplicated attention dates")
    a = a.set_index("date").reindex(pd.date_range("2019-01-01", "2025-12-31"))
    a.index.name = "date"
    scales = attention_scales()
    for name in SERIES:
        for lag in range(8):
            a[f"{name}_l{lag}"] = a[name].shift(lag) / scales[name]
        a[f"{name}_cum7"] = a[name].rolling(7, min_periods=7).sum() / (scales[name] * np.sqrt(7))
    return a.reset_index()


def in_event_window(dates: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates)
    mask = pd.Series(False, index=dates.index)
    for event in EVENTS:
        mask |= dates.between(event - pd.Timedelta(days=7), event + pd.Timedelta(days=7))
    return mask


def trust_dates() -> pd.DatetimeIndex:
    # Explicit user exception to the loader-only rule, limited to the H3 signal.
    d = pd.read_csv(ROOT / "inputs" / "trust_signals.csv",
                    usecols=["date", "release_type", "contains_seafood_test", "source"])
    dates = pd.to_datetime(d["date"], errors="coerce")
    mask = d.release_type.eq("regular_briefing") & d.contains_seafood_test.eq("Y")
    if "source" in d.columns:
        mask &= ~d.source.eq("missing")
    return pd.DatetimeIndex(dates[mask].dropna().drop_duplicates().sort_values())


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Holm correction requires finite p-values")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p), dtype=float)
    result[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result
