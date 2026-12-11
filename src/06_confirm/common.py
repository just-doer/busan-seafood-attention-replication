"""06_confirm 공용 함수. 사전등록(docs/hypotheses_H4plus.md, 커밋 17dff1c, OSF 6cg8k)과
logs/deviations.md "사전등록 보완(결과 확인 전)"의 조작적 정의를 그대로 구현한다.

데이터는 src/loader.py의 load()(발견용)와 load_confirm()(확인용, 읽기 전 해시 검사)로만 읽는다 (loader_guard 검사 대상).
발견 단계(src/05_discover)와 같은 정의:
  - 비정상 관심 abn_news·abn_search (03 단계, 2019–2022 AR(7) 고정 계수), 시차 0..7일·t−6..t 7일 누적 (달력일)
  - 관심 척도: 발견 표본(2019–2022) 표준편차로 나눈다. 7일 누적은 SD×√7 (05 firm_b와 같음)
  - 가격: main_set=Y 어종×어종상태, dlogp = 로그 단가 − 직전 거래일 로그 단가 (간격 ≤ 7일), vol_shock = 로그 물량 − 계열 평균
  - 기업: 시장모형 AR, 유형별 매출 비중 4개(FY2021), 표준화 로그 자산(FY2021)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.common import ROOT, load_config, split_date
from src.loader import load, load_confirm

CFG = load_config()
D = CFG["discover"]
C = CFG["confirm"]
SEED = CFG["seed"]
OUT = ROOT / CFG["paths"]["confirm_out"]
ATT = ["abn_news", "abn_search"]
L = D["attention_lags"]
SHARES = {"sh_distant": "원양", "sh_coastal": "연근해양식", "sh_surimi": "가공_연육", "sh_proc_other": "가공_기타"}
REG_ATT = ["abn_search_l0", "abn_search_l1", "abn_search_cum7", "abn_news_l0", "abn_news_l1", "abn_news_cum7"]
EVENTS = [pd.Timestamp(x) for x in C["events"]]
WIN = C["event_window_days"]


def out_dir():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(out_dir() / f"{name}.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- 관심

def attention_both() -> tuple[pd.DataFrame, pd.Series]:
    """발견+확인 관심 일별 계열 (확인 표본 첫 7일의 시차에 2022년 말 값을 쓰기 위해 붙인다)과 발견 표본 SD."""
    a0 = load("attention_daily", columns=["date"] + ATT)
    a1 = load_confirm("attention_daily", columns=["date"] + ATT)
    sd = a0[ATT].std()  # 05 firm_b와 같은 계산 (2019–2022 전체 일, 첫 7일 결측 제외)
    a = pd.concat([a0, a1], ignore_index=True).sort_values("date").reset_index(drop=True)
    assert a.date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert a.loc[a.date >= split_date(), ATT].notna().all().all()
    return a, sd


def attention_features(a: pd.DataFrame, sd: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """date + 표준화 시차(0..L)·7일 누적. 열 이름은 05와 같다 (abn_search_l3, abn_news_cum7 …)."""
    out = a[["date"]].copy()
    cols = []
    for v in ATT:
        for k in range(L + 1):
            out[f"{v}_l{k}"] = a[v].shift(k) / sd[v]
            cols.append(f"{v}_l{k}")
        out[f"{v}_cum7"] = a[v].rolling(7, min_periods=7).sum() / (sd[v] * np.sqrt(7))
        cols.append(f"{v}_cum7")
    return out, cols


def shuffle_dates(a: pd.DataFrame, rng: np.random.Generator, keep: np.ndarray) -> pd.DataFrame:
    """확인 표본 날짜(keep=True)끼리 관심 두 계열을 같은 순열로 섞는다 (05 shuffle_attention과 같은 방식)."""
    b = a.copy()
    idx = np.flatnonzero(keep & b[ATT].notna().all(axis=1).to_numpy())
    b.loc[idx, ATT] = a.loc[rng.permutation(idx), ATT].to_numpy()
    return b


def in_event_window(dates: pd.Series) -> np.ndarray:
    m = np.zeros(len(dates), dtype=bool)
    for e in EVENTS:
        m |= ((dates >= e - pd.Timedelta(days=WIN)) & (dates <= e + pd.Timedelta(days=WIN))).to_numpy()
    return m


# ---------------------------------------------------------------- 신뢰 신호 (H3)

def trust_days(kind: str = "regular") -> pd.DataFrame:
    """inputs/trust_signals.csv → date, S (그날 신뢰 신호 발표가 있으면 1). kind: regular(주 지표)·adhoc(보조)."""
    t = pd.read_csv(ROOT / "inputs" / "trust_signals.csv", dtype={"contains_seafood_test": str})
    if kind == "regular":
        t = t[(t.release_type == "regular_briefing") & (t.contains_seafood_test == "Y")]
    else:
        t = t[t.adhoc_release == "Y"]
    d = pd.to_datetime(t.date.dropna()).drop_duplicates()
    return pd.DataFrame({"date": d, "S": 1})


def adhoc_window(dates: pd.Series) -> np.ndarray:
    """별도 발표(adhoc) 보조 지표: 발표일부터 6일 뒤까지 7일 창이면 1."""
    m = np.zeros(len(dates))
    for d in trust_days("adhoc").date:
        m[((dates >= d) & (dates <= d + pd.Timedelta(days=6))).to_numpy()] = 1
    return m


def weekly_switch_date() -> pd.Timestamp:
    """정례 브리핑이 주 1회로 바뀐 날: 225차(2024-05-13) 공지 '다음주부터 주 1회, 수요일 서면 브리핑'에 따라
    config trust_signals.weekly_switch.effective_from 이후 첫 정례 브리핑 날짜."""
    w = CFG["trust_signals"]["weekly_switch"]
    t = pd.read_csv(ROOT / "inputs" / "trust_signals.csv")
    t = t[(t.release_type == "regular_briefing") & t.date.notna()]
    ann = t[t.briefing_no == w["announce_briefing_no"]]
    assert len(ann) == 1 and str(ann.date.iloc[0]) == w["announce_date"], "전환 공지 회차·날짜가 trust_signals.csv와 다름"
    d = pd.to_datetime(t.date)
    return d[d >= pd.Timestamp(w["effective_from"])].min()


# ---------------------------------------------------------------- 가격

def price_frame() -> pd.DataFrame:
    """확인 표본 main_set=Y 어종×어종상태 일별 행 (05 price_frame과 같은 정의, 확인 표본 안에서만 차분)."""
    p = load_confirm("panel_species_daily", columns=["date", "species_code", "state_code", "main_set", "kg", "price_kg"])
    p = p[p.main_set == "Y"].dropna(subset=["price_kg"]).copy()
    p = p.sort_values(["species_code", "state_code", "date"]).reset_index(drop=True)
    p["series"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    p["logp"] = np.log(p.price_kg)
    p["logkg"] = np.log(p.kg)
    g = p.groupby("series")
    p["gap"] = g.date.diff().dt.days
    p["dlogp"] = p.logp - g.logp.shift(1)
    p["vol_shock"] = p.logkg - g.logkg.transform("mean")
    p["month"] = p.date.dt.month
    p["dow"] = p.date.dt.dayofweek
    return p[p.gap.notna() & (p.gap <= D["max_gap_days"])].reset_index(drop=True)


def panel_fe(x: pd.DataFrame, y: str, regs: list[str]):
    """H1 모형: y ~ regs + vol_shock + 월·요일 더미 + 계열 고정효과, 계열·날짜 이중 군집 (linearmodels PanelOLS)."""
    from linearmodels.panel import PanelOLS

    d = x.set_index(["series", "date"])
    md = pd.get_dummies(d.month, prefix="m", drop_first=True, dtype=float)
    dd = pd.get_dummies(d.dow, prefix="dow", drop_first=True, dtype=float)
    X = pd.concat([d[regs + ["vol_shock"]], md, dd], axis=1)
    # 계열 평균을 뺀 설계행렬에서 앞 열들과 선형 종속인 열은 뺀다 (예: 주간 브리핑만 있는 기간의 S = 수요일 더미).
    # 앞에 둔 관심·상호작용 열이 빠지면 멈춘다.
    Xd = (X - X.groupby(level=0).transform("mean")).to_numpy()
    keep, dropped = [], []
    for j, col in enumerate(X.columns):
        if np.linalg.matrix_rank(Xd[:, keep + [j]], tol=1e-8 * max(1, len(Xd))) == len(keep) + 1:
            keep.append(j)
        else:
            dropped.append(col)
    bad = [col for col in dropped if col in regs and not (col.startswith("S") or col == "R")]
    assert not bad, f"관심 관련 열이 선형 종속: {bad}"
    res = PanelOLS(d[y], X.iloc[:, keep], entity_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)
    res.dropped_collinear = dropped
    return res


def lincomb(res, names: list[str]) -> tuple[float, float]:
    """계수 합과 SE (군집 공분산)."""
    b = res.params[names].sum()
    V = res.cov.loc[names, names].to_numpy()
    return float(b), float(np.sqrt(V.sum()))


def n_clusters(x: pd.DataFrame) -> int:
    return int(min(x.series.nunique(), x.date.nunique()))


# ---------------------------------------------------------------- 기업

def firm_returns() -> pd.DataFrame:
    cols = ["date", "stock_code", "name", "mkt_index", "is_holding", "ret", "mkt_ret", "zero_volume"] + list(SHARES)
    f = pd.concat([load("panel_firm", columns=cols), load_confirm("panel_firm", columns=cols)], ignore_index=True)
    return f.sort_values(["stock_code", "date"]).reset_index(drop=True)


def firm_panel(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """확인 표본 일별 AR: 기업별 시장모형을 confirm.market_model_est(2021–2022, 발견 단계 '앞 2년 추정'과 같은 구조)로 추정."""
    e0, e1 = (pd.Timestamp(v) for v in C["market_model_est"])
    betas, ars = [], []
    for sc, g in f.groupby("stock_code"):
        est = g[(g.date >= e0) & (g.date <= e1)].dropna(subset=["ret", "mkt_ret"])
        res = sm.OLS(est.ret, sm.add_constant(est.mkt_ret)).fit()
        betas.append({"stock_code": sc, "name": g.name.iloc[0], "n_est": int(res.nobs), "alpha": res.params["const"],
                      "beta": res.params["mkt_ret"], "r2": res.rsquared, "resid_sd": float(np.sqrt(res.scale))})
        w = g[g.date >= split_date()].dropna(subset=["ret", "mkt_ret"]).copy()
        w["ar"] = w.ret - res.params["const"] - res.params["mkt_ret"] * w.mkt_ret
        ars.append(w)
    ar = pd.concat(ars, ignore_index=True)
    ch = load("firm_chars_fy2021", columns=["stock_code", "log_assets"])
    n0 = len(ar)
    ar = ar.merge(ch, on="stock_code", how="left", validate="many_to_one")
    assert len(ar) == n0 and ar.log_assets.notna().all()
    return pd.DataFrame(betas), ar


def discovery_logassets_moments() -> tuple[float, float]:
    """05 firm_b의 표준화 기준(2021–2022 기업-일 AR 행의 log_assets 평균·SD)을 그대로 다시 계산한다."""
    f = load("panel_firm", columns=["date", "stock_code", "ret", "mkt_ret"])
    r0, r1 = (pd.Timestamp(v) for v in D["market_model_ar"])
    w = f[(f.date >= r0) & (f.date <= r1)].dropna(subset=["ret", "mkt_ret"])
    ch = load("firm_chars_fy2021", columns=["stock_code", "log_assets"])
    la = w.merge(ch, on="stock_code", how="left", validate="many_to_one").log_assets
    return float(la.mean()), float(la.std())


def share01(s: pd.Series) -> np.ndarray:
    return (s / 100 if s.max() > 1.5 else s).to_numpy()


def ols_cluster(y: np.ndarray, X: pd.DataFrame, groups: np.ndarray):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": groups})


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()
