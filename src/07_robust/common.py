"""07_robust 공용 함수. 모두 보조 분석이며 사전등록 판정(확인 단계 판정표 T32_verdicts)을 바꾸지 않는다.

확인 단계(src/06_confirm, 커밋 b43ddd5에서 고정)의 정의·함수를 그대로 가져다 쓰고, 한 가지씩만 바꾼다.
데이터는 src/loader.py의 load()·load_confirm()(읽기 전 해시 검사)로만 읽는다 (loader_guard 검사 대상).
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.common import ROOT, load_config, split_date
from src.loader import load, load_confirm

c = importlib.import_module("src.06_confirm.common")
CFG = load_config()
R = CFG["robust"]
OUT = ROOT / CFG["paths"]["robust_out"]
ALPHA = c.C["alpha"]
BOUND = c.C["tost_bound"]
NOTE = "보조 분석: 사전등록 판정(확인 단계 T32) 불변"


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.insert(0, "analysis_status", NOTE)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def lag_cols(v: str, L: int = c.L, tag: str = "l") -> list[str]:
    return [f"{v}_{tag}{k}" for k in range(L + 1)]


LAGS = lag_cols("abn_search") + lag_cols("abn_news")


# ---------------------------------------------------------------- 관심

def attention_nnews_all() -> tuple[pd.DataFrame, pd.Series]:
    """뉴스 지표를 n_news(전체 기사 수)로 바꾼 비정상 관심. 03 단계와 같은 방법(요일 효과 AR(7), 2019–2022 고정 계수,
    전 기간 적용)으로 다시 만든다. 반환 열 이름은 abn_news(=n_news 기반), abn_search(원래 값)이고 SD는 발견 표본."""
    ab = importlib.import_module("src.03_attention.abnormal")
    a0 = load("attention_daily", columns=["date", "n_news", "abn_search"])
    a1 = load_confirm("attention_daily", columns=["date", "n_news", "abn_search"])
    a = pd.concat([a0, a1], ignore_index=True).sort_values("date").reset_index(drop=True)
    assert a.date.diff().dropna().eq(pd.Timedelta(days=1)).all() and a.n_news.notna().all()
    disc = a.date < split_date()
    r, _, info = ab.fit_apply(a.n_news.astype(float), a.date, disc)
    a["abn_news"] = r
    a = a[["date", "abn_news", "abn_search"]]
    sd = a.loc[disc, c.ATT].std()
    return a, sd


def weekly_attention(a: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    """주(월–일) 합 / (일 SD × √7), 이번 주(w0)와 지난주(w1). 7일이 다 있는 주만."""
    w = a.assign(week_start=a.date - pd.to_timedelta(a.date.dt.dayofweek, unit="D"))
    g = w.groupby("week_start")
    out = g[c.ATT].sum(min_count=7)
    out = out[g.size() == 7]
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="7D"))
    res = pd.DataFrame(index=out.index)
    for v in c.ATT:
        z = out[v] / (sd[v] * np.sqrt(7))
        res[f"{v}_w0"] = z
        res[f"{v}_w1"] = z.shift(1)
    return res.rename_axis("week_start").reset_index()


# ---------------------------------------------------------------- 가격

def diff_frame(p: pd.DataFrame, key: str, tcol: str = "date", max_gap: int | None = None) -> pd.DataFrame:
    """계열(key)별 로그 단가 차분·물량 충격. 06 price_frame과 같은 계산 (max_gap 기본 = discover.max_gap_days)."""
    max_gap = c.D["max_gap_days"] if max_gap is None else max_gap
    p = p.dropna(subset=["price_kg"]).copy()
    p = p[(p.price_kg > 0) & (p.kg > 0)]
    p = p.sort_values([key, tcol]).reset_index(drop=True)
    p["series"] = p[key]
    p["logp"] = np.log(p.price_kg)
    p["logkg"] = np.log(p.kg)
    g = p.groupby("series")
    p["gap"] = g[tcol].diff().dt.days
    p["dlogp"] = p.logp - g.logp.shift(1)
    p["vol_shock"] = p.logkg - g.logkg.transform("mean")
    p["date"] = p[tcol]
    p["month"] = p.date.dt.month
    p["dow"] = p.date.dt.dayofweek if tcol == "date" else 0
    return p[p.gap.notna() & (p.gap <= max_gap)].reset_index(drop=True)


def species_daily(filter_fn) -> pd.DataFrame:
    p = load_confirm("panel_species_daily", columns=["date", "species_code", "state_code", "main_set", "miss_rate_disc",
                                                      "species_name", "kg", "price_kg"])
    p = p[filter_fn(p)].copy()
    p["key"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    return diff_frame(p, "key")


def merge_att(x: pd.DataFrame, af: pd.DataFrame, cols: list[str], on: str = "date", drop_partial: bool = False) -> pd.DataFrame:
    """관심 붙이기. drop_partial=True(주간)이면 7일이 다 없는 주(확인 표본 마지막 2025-12-29 주)를 빼고 알린다."""
    x = x.merge(af, on=on, how="left", validate="many_to_one")
    miss = x[cols].isna().any(axis=1)
    if drop_partial and miss.any():
        print(f"   관심 7일이 다 없는 주 제외: {sorted(x.loc[miss, on].dt.date.astype(str).unique())} ({int(miss.sum())}행)")
        x = x[~miss].reset_index(drop=True)
    assert x[cols].notna().all().all(), "관심 결측"
    return x


def cum_test(res, names: list[str], dfree: int) -> dict:
    """계수 합(누적 효과), 양측 p, TOST(±BOUND), 90% 구간, 최소 동등성 경계 (06 price H4와 같은 계산)."""
    b, se = c.lincomb(res, names)
    t = b / se
    tq = stats.t.ppf(1 - ALPHA, dfree)
    lo, hi = b - tq * se, b + tq * se
    p_lo = float(stats.t.sf((b + BOUND) / se, dfree))
    p_hi = float(stats.t.cdf((b - BOUND) / se, dfree))
    outside = (lo > BOUND) or (hi < -BOUND)
    p_tost = max(p_lo, p_hi)
    return {"coef": b, "se": se, "t": t, "p_two_sided": float(2 * stats.t.sf(abs(t), dfree)),
            "ci90_lo": lo, "ci90_hi": hi, "p_tost": p_tost, "min_equiv_bound": max(abs(lo), abs(hi)),
            "tost_component": "동등" if p_tost < ALPHA else ("경계 밖(효과 있음)" if outside else "정밀도 부족"),
            "df_t": dfree}


def h1_h4(x: pd.DataFrame, label: str, lags: dict[str, list[str]], window_mask: np.ndarray, extra: dict | None = None) -> list[dict]:
    """같은 표본으로 H1(전체 행)과 H4(사건 창 밖 행) 모형을 돌려 관심 계열별 누적 효과를 돌려준다."""
    regs = [r for v in lags.values() for r in v]
    rows = []
    for test, xx in [("H1", x), ("H4", x[~window_mask].reset_index(drop=True))]:
        res = c.panel_fe(xx, "dlogp", regs)
        dfree = c.n_clusters(xx) - 1
        for v, names in lags.items():
            rows.append({"check": label, "test": test, "attention": v, "stat": "sum_lags", **cum_test(res, names, dfree),
                         "n_obs": int(res.nobs), "n_series": int(xx.series.nunique()), "n_dates": int(xx.date.nunique()),
                         **(extra or {})})
    return rows


# ---------------------------------------------------------------- 기업

def kospi_only(f: pd.DataFrame) -> pd.DataFrame:
    """모든 기업의 시장수익률을 KOSPI로 (주 명세: 유가→KOSPI, 코스닥→KOSDAQ). KOSPI 수익률은 같은 날 KOSPI 기업 행에서 가져온다."""
    k = f[f.mkt_index == "KOSPI"].dropna(subset=["mkt_ret"]).groupby("date").mkt_ret
    assert (k.nunique() <= 1).all(), "같은 날 KOSPI 수익률이 여러 값"
    k = k.first()
    g = f.copy()
    m = g.mkt_index != "KOSPI"
    g.loc[m, "mkt_ret"] = g.loc[m, "date"].map(k).to_numpy()
    g.loc[m, "mkt_index"] = "KOSPI"
    return g


def ols_p(y: np.ndarray, X: pd.DataFrame, groups: np.ndarray, term: str) -> tuple[float, float, float]:
    r = c.ols_cluster(y, X, groups)
    return float(r.params[term]), float(r.bse[term]), float(r.pvalues[term])


def market_model_resid(ret: np.ndarray, mkt: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(ret)), mkt])
    b = np.linalg.lstsq(X, ret, rcond=None)[0]
    return float(b[0]), float(b[1])


__all__ = ["c", "R", "OUT", "ALPHA", "BOUND", "NOTE", "save", "lag_cols", "LAGS", "attention_nnews_all", "weekly_attention",
           "diff_frame", "species_daily", "merge_att", "cum_test", "h1_h4", "kospi_only", "ols_p", "market_model_resid",
           "load", "load_confirm", "split_date", "sm", "stats", "np", "pd"]
