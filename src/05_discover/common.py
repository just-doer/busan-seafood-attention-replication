"""05_discover 공용 함수. 데이터는 src/loader.py의 load()로만 읽는다 (CLAUDE.md 규칙 1, loader_guard 검사 대상).

- attention_features(): abn_news·abn_search의 0..L일 시차와 t−6..t 7일 누적 (달력일 기준)
- shuffle_attention(): 관심 계열의 날짜를 무작위로 섞은 뒤 시차를 다시 만든다 (우연 비교 기준)
- price_frame(): 분석 A 표본 (main_set=Y 어종×어종상태, 일별 로그 단가 변화)
- firm_frame(): 분석 B 표본 (시장모형 비정상수익률 2021–2022 + 기업 특성)
- monthly_folds(): 월 단위 확장 창 시계열 교차검증 (학습은 시험 달 이전 달만)
- enable_exclusion() / drop_window(): 극단일 제외 강건성 (config discover.exclude_e1_window, 2021-04-06 ~ 2021-04-20).
  켜면 ① 결과 날짜가 창 안인 행을 뺀다 ② 셔플은 창 밖 날짜끼리만 섞는다 (창 안 관심 값이 다른 날로 옮겨 가지 않게)
  ③ 산출은 output/discovery/excl_E1window/ 에 같은 파일명으로 쓴다. 관심 시차는 달력 계열에서 만들므로
  창 직후 행(2021-04-21 ~ 04-27)의 시차 열에는 창 안 날짜의 관심 값이 남는다. 모형 설정은 바꾸지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.common import ROOT, load_config
from src.loader import load

CFG = load_config()
D = CFG["discover"]
SEED = CFG["seed"]
OUT = ROOT / CFG["paths"]["discovery_out"]
ATT = ["abn_news", "abn_search"]
SHARES = {"sh_distant": "원양", "sh_coastal": "연근해양식", "sh_surimi": "가공_연육", "sh_proc_other": "가공_기타"}

EXCL_WINDOW: tuple[pd.Timestamp, pd.Timestamp] | None = None
EXCL_DIRNAME = "excl_E1window"


def enable_exclusion() -> None:
    global EXCL_WINDOW, OUT
    w0, w1 = (pd.Timestamp(v) for v in D["exclude_e1_window"])
    EXCL_WINDOW = (w0, w1)
    OUT = ROOT / CFG["paths"]["discovery_out"] / EXCL_DIRNAME
    print(f"극단일 제외: {w0.date()} ~ {w1.date()} → 산출 {OUT}")


def parse_args() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-e1", action="store_true", help="2021-04-06 ~ 04-20 제외 강건성")
    if ap.parse_args().exclude_e1:
        enable_exclusion()


def in_window(dates: pd.Series) -> np.ndarray:
    if EXCL_WINDOW is None:
        return np.zeros(len(dates), dtype=bool)
    return ((dates >= EXCL_WINDOW[0]) & (dates <= EXCL_WINDOW[1])).to_numpy()


def drop_window(x: pd.DataFrame) -> pd.DataFrame:
    return x[~in_window(x.date)].reset_index(drop=True)


BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def out_dir():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def attention_daily() -> pd.DataFrame:
    a = load("attention_daily", columns=["date"] + ATT).sort_values("date").reset_index(drop=True)
    assert a.date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    return a


def attention_features(a: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """a: date, abn_news, abn_search (연속 달력일). 반환: date + 시차·누적 열."""
    L = D["attention_lags"]
    out = a[["date"]].copy()
    cols = []
    for v in ATT:
        for k in range(L + 1):
            out[f"{v}_l{k}"] = a[v].shift(k)
            cols.append(f"{v}_l{k}")
        out[f"{v}_cum7"] = a[v].rolling(7, min_periods=7).sum()
        cols.append(f"{v}_cum7")
    return out, cols


def shuffle_attention(a: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """관심 두 계열의 값을 같은 순열로 날짜를 섞는다 (두 계열의 같은 날 관계는 유지). 첫 7일 결측은 제자리.
    극단일 제외가 켜져 있으면 창 안 날짜도 제자리 (창 밖 날짜끼리만 섞음)."""
    b = a.copy()
    ok = b[ATT].notna().all(axis=1).to_numpy() & ~in_window(b.date)
    idx = np.flatnonzero(ok)
    perm = rng.permutation(idx)
    b.loc[idx, ATT] = a.loc[perm, ATT].to_numpy()
    return b


def price_frame() -> pd.DataFrame:
    """분석 A: main_set=Y 어종×어종상태의 일별 행. 목표 dlogp = 로그 단가 − 직전 거래일 로그 단가 (간격 ≤ max_gap_days)."""
    p = load("panel_species_daily", columns=["date", "species_code", "state_code", "main_set", "kg", "price_kg"])
    p = p[p.main_set == "Y"].dropna(subset=["price_kg"]).copy()
    p = p.sort_values(["species_code", "state_code", "date"]).reset_index(drop=True)
    p["series"] = p.species_code + "_" + p.state_code
    p["logp"] = np.log(p.price_kg)
    p["logkg"] = np.log(p.kg)
    g = p.groupby("series")
    p["gap"] = g.date.diff().dt.days
    p["dlogp"] = p.logp - g.logp.shift(1)
    p["vol_shock"] = p.logkg - g.logkg.transform("mean")  # 어종×어종상태 2019–2022 평균 대비 로그 물량 편차
    p["month"] = p.date.dt.month
    p["dow"] = p.date.dt.dayofweek
    p = p[p.gap.notna() & (p.gap <= D["max_gap_days"])].copy()
    for c in ("species_code", "state_code"):
        p[c] = p[c].astype("category")
    return p


def market_model() -> tuple[pd.DataFrame, pd.DataFrame]:
    """기업별 시장모형 ret = α + β·mkt_ret (추정 market_model_est), AR = ret − α̂ − β̂·mkt_ret (market_model_ar)."""
    f = load("panel_firm", columns=["date", "stock_code", "name", "mkt_index", "ret", "mkt_ret", "zero_volume"] + list(SHARES))
    e0, e1 = (pd.Timestamp(x) for x in D["market_model_est"])
    r0, r1 = (pd.Timestamp(x) for x in D["market_model_ar"])
    betas, ars = [], []
    for sc, g in f.groupby("stock_code"):
        est = g[(g.date >= e0) & (g.date <= e1)].dropna(subset=["ret", "mkt_ret"])
        res = sm.OLS(est.ret, sm.add_constant(est.mkt_ret)).fit()
        betas.append({"stock_code": sc, "name": g.name.iloc[0], "mkt_index": g.mkt_index.iloc[0], "n_est": int(res.nobs),
                      "alpha": res.params["const"], "beta": res.params["mkt_ret"], "beta_se": res.bse["mkt_ret"],
                      "r2": res.rsquared, "resid_sd": float(np.sqrt(res.scale)),
                      "zero_volume_days_est": int(est.zero_volume.sum())})
        w = g[(g.date >= r0) & (g.date <= r1)].dropna(subset=["ret", "mkt_ret"]).copy()
        w["ar"] = w.ret - res.params["const"] - res.params["mkt_ret"] * w.mkt_ret
        ars.append(w)
    return pd.DataFrame(betas), pd.concat(ars, ignore_index=True)


def firm_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    betas, ar = market_model()
    ch = load("firm_chars_fy2021", columns=["stock_code", "log_assets", "debt_ratio", "fs_div"])
    n0 = len(ar)
    ar = ar.merge(ch, on="stock_code", how="left", validate="many_to_one")
    assert len(ar) == n0 and ar[["log_assets", "debt_ratio"]].notna().all().all()
    return betas, ar


def monthly_folds(dates: pd.Series, first_test: str) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """월 단위 확장 창: 시험 달 m마다 학습 = m 이전 모든 행, 시험 = m의 행. 미래 행으로 학습하지 않는다."""
    m = dates.dt.to_period("M")
    folds = []
    for tm in sorted(m[m >= pd.Period(first_test, "M")].unique()):
        tr, te = np.flatnonzero(m < tm), np.flatnonzero(m == tm)
        assert dates.iloc[tr].max() < dates.iloc[te].min()
        folds.append((tr, te, str(tm)))
    return folds


def oos_r2(y: np.ndarray, pred: np.ndarray, bench: np.ndarray) -> float:
    """표본 밖 R² = 1 − Σ(y−ŷ)² / Σ(y−학습평균)²."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - bench) ** 2))


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 110, "savefig.dpi": 200,
                         "font.size": 9})
    return plt


def save_fig(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir() / f"{name}.{ext}", bbox_inches="tight")
