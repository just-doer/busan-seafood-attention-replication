"""09_revision 공용 (리뷰 대응, 2026-12-12). 모든 분석은 사후(post hoc) 탐색 분석이다.

사전등록 확인분석 코드(src/06_confirm), 결과(output/confirm), 판정(T32)은 바꾸지 않는다. 06의 정의·함수를 가져다 쓰기만 한다.
데이터는 src/loader.py의 load()·load_confirm()(읽기 전 해시 검사)로만 읽는다 (06 common 함수를 거친다).
결과: results/revision/. 난수 시드: config.yaml seed.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from scipy import stats

from src.common import ROOT, load_config

c = importlib.import_module("src.06_confirm.common")
CFG = load_config()
SEED = CFG["seed"]
OUT = ROOT / "results" / "revision"
NOTE = "사후(post hoc) 탐색 분석: 사전등록 판정 H1–H6 불변"
ALPHA = c.C["alpha"]
BOUND = c.C["tost_bound"]


def lag_cols(v: str) -> list[str]:
    return [f"{v}_l{k}" for k in range(c.L + 1)]


LAGS = lag_cols("abn_search") + lag_cols("abn_news")


def save(df: pd.DataFrame, name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df.insert(0, "analysis_status", NOTE)
    p = OUT / f"{name}.csv"
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p.name


def price_x(a: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    """06 price.build와 같은 가격 행(확인 표본 main_set) + 관심 시차 특성. a는 2019–2025 일별 관심 계열."""
    af, _ = c.attention_features(a, sd)
    p = c.price_frame()
    x = p.merge(af, on="date", how="left", validate="many_to_one")
    assert x[LAGS].notna().all().all()
    return x


def h4_rows(x: pd.DataFrame, label: str, scale: dict[str, float] | None = None) -> list[dict]:
    """06 price.py의 H4 주 통계(사건 창 밖, 0–7일 계수 합, TOST ±0.005)와 같은 계산. scale은 열 단위 환산 배수."""
    xo = x[~c.in_event_window(x.date)].reset_index(drop=True)
    r = c.panel_fe(xo, "dlogp", LAGS)
    dfree = c.n_clusters(xo) - 1
    tq = stats.t.ppf(1 - ALPHA, dfree)
    rows = []
    for v in ("abn_search", "abn_news"):
        b, se = c.lincomb(r, lag_cols(v))
        p_lo = float(stats.t.sf((b + BOUND) / se, dfree))
        p_hi = float(stats.t.cdf((b - BOUND) / se, dfree))
        lo, hi = b - tq * se, b + tq * se
        rows.append({"model": label, "attention": v, "sum_beta": b, "se": se, "ci90_lo": lo, "ci90_hi": hi,
                     "p_tost": max(p_lo, p_hi), "tost_pass_0.005": max(p_lo, p_hi) < ALPHA,
                     "min_equiv_bound": max(abs(lo), abs(hi)), "n_obs": int(r.nobs),
                     "n_series": int(xo.series.nunique()), "n_dates": int(xo.date.nunique()), "df_t": dfree})
    return rows
