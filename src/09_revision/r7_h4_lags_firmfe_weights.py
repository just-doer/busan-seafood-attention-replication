"""리뷰 2차 사후(post hoc) 탐색 분석 11–13. 사전등록 판정 H1–H6 불변.

11) H4 주모형(06 price.py와 같은 모형·표본: 사건 창 밖, 116계열)의 시차별 계수 β0..β7(SE)과 부분합 Σ(0–1), Σ(0–3), Σ(0–7).
    SE는 계열·날짜 이중 군집 공분산으로 계산 (lincomb). 검색·뉴스 각각.
12) 기업 패널 H2c(관심 × 연근해양식 비중, 관심 6개)와 H6(관심 × 표준화 로그 자산, 주 = abn_news_cum7)을
    기업 고정효과를 넣어 다시 추정. 비중·로그 자산은 기업 안 상수라 고정효과에 흡수되고 상호작용만 남는다.
    SE는 06과 같은 날짜 군집. 같은 코드로 고정효과 없는 기존 모형도 다시 돌려 output 표(T29, T31)와 같은지 보인다.
13) H4 주모형을 물량 가중 WLS로 다시 추정: 가중치 = 계열별 발견기간(2019–2022) 거래일 평균 물량(kg).
    가중치 1로 돌린 값이 06과 같은지 함께 보인다. TOST ±0.005, 90% CI, 최소 등가 경계.
산출: results/revision/R7a_H4_lag_coefs.csv, R7b_firm_fe.csv, R7c_H4_volume_weighted.csv
실행: python -m src.09_revision.r7_h4_lags_firmfe_weights
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

rv = importlib.import_module("src.09_revision.common")
firm = importlib.import_module("src.06_confirm.firm")
c = rv.c


def panel_fe_w(x: pd.DataFrame, regs: list[str], w: pd.Series | None):
    """06 panel_fe와 같은 설계(관심 + vol_shock + 월·요일 더미 + 계열 FE, 이중 군집)에 가중치만 더한다."""
    from linearmodels.panel import PanelOLS
    d = x.set_index(["series", "date"])
    md = pd.get_dummies(d.month, prefix="m", drop_first=True, dtype=float)
    dd = pd.get_dummies(d.dow, prefix="dow", drop_first=True, dtype=float)
    X = pd.concat([d[regs + ["vol_shock"]], md, dd], axis=1)
    kw = {} if w is None else {"weights": pd.Series(w.to_numpy(), index=d.index)}
    return PanelOLS(d["dlogp"], X, entity_effects=True, drop_absorbed=True, **kw).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)


def tost_row(res, names, dfree, extra) -> dict:
    b, se = c.lincomb(res, names)
    tq = stats.t.ppf(1 - rv.ALPHA, dfree)
    lo, hi = b - tq * se, b + tq * se
    p = max(stats.t.sf((b + rv.BOUND) / se, dfree), stats.t.cdf((b - rv.BOUND) / se, dfree))
    return {**extra, "sum_beta": b, "se": se, "ci90_lo": lo, "ci90_hi": hi, "p_two_sided": 2 * stats.t.sf(abs(b / se), dfree),
            "p_tost": p, "tost_pass_0.005": p < rv.ALPHA, "min_equiv_bound": max(abs(lo), abs(hi)), "df_t": dfree}


def lags_table(xo: pd.DataFrame) -> pd.DataFrame:
    res = c.panel_fe(xo, "dlogp", rv.LAGS)
    dfree = c.n_clusters(xo) - 1
    rows = []
    for v in c.ATT:
        names = rv.lag_cols(v)
        for k, n in enumerate(names):
            b, se = float(res.params[n]), float(res.std_errors[n])
            rows.append({"attention": v, "term": f"beta_{k}", "coef": b, "se": se, "t": b / se,
                         "p_two_sided": 2 * stats.t.sf(abs(b / se), dfree)})
        for lab, sub in [("sum_0_1", names[:2]), ("sum_0_3", names[:4]), ("sum_0_7", names)]:
            b, se = c.lincomb(res, sub)
            rows.append({"attention": v, "term": lab, "coef": b, "se": se, "t": b / se, "p_two_sided": 2 * stats.t.sf(abs(b / se), dfree)})
    out = pd.DataFrame(rows)
    out["n_obs"], out["df_t"] = int(res.nobs), dfree
    return out


def firm_fe() -> pd.DataFrame:
    f = c.firm_returns()
    _, ar = c.firm_panel(f)
    a, sd = c.attention_both()
    x = firm.build(ar, a, sd)
    mu, sdl = c.discovery_logassets_moments()
    x["la"] = (x.log_assets - mu) / sdl
    groups = x.date.dt.strftime("%Y%m%d").astype(int).to_numpy()
    y = x.ar.to_numpy()
    fd = pd.get_dummies(x.stock_code, prefix="firm", drop_first=True, dtype=float)
    rows = []
    for att in c.REG_ATT:
        z = x[att].to_numpy()
        for mod, mvar in [("H2c x sh_coastal", c.share01(x["sh_coastal"])), ("H6 x log assets", x.la.to_numpy())]:
            r0 = c.ols_cluster(y, pd.DataFrame({"z": z, "m": mvar, "z_x_m": z * mvar}), groups)
            X1 = pd.concat([pd.DataFrame({"z": z, "z_x_m": z * mvar}), fd.reset_index(drop=True)], axis=1)
            r1 = sm.OLS(y, sm.add_constant(X1)).fit(cov_type="cluster", cov_kwds={"groups": groups})
            for lab, r in [("no firm FE (06 model)", r0), ("firm FE", r1)]:
                rows.append({"model": mod, "attention": att, "spec": lab, "b_z": r.params["z"], "se_z": r.bse["z"],
                             "interaction": r.params["z_x_m"], "se_interaction": r.bse["z_x_m"], "p_cluster": r.pvalues["z_x_m"],
                             "n": int(r.nobs), "primary": (mod.startswith("H6") and att == "abn_news_cum7") or mod.startswith("H2c")})
    out = pd.DataFrame(rows)
    for (mod, spec), g in out[out.model.str.startswith("H2c")].groupby(["model", "spec"]):
        out.loc[g.index, "p_holm6"] = c.holm(g.p_cluster.tolist())
    return out


def weighted(xo: pd.DataFrame) -> pd.DataFrame:
    p = c.load("panel_species_daily", columns=["species_code", "state_code", "main_set", "kg", "price_kg"])
    p = p[(p.main_set == "Y") & p.price_kg.notna()]
    wk = (p.assign(series=p.species_code.astype(str) + "_" + p.state_code.astype(str)).groupby("series").kg.mean())
    w = xo.series.map(wk)
    assert w.notna().all()
    dfree = c.n_clusters(xo) - 1
    rows = []
    for lab, ww in [("unweighted (= 06 H4)", None), ("weights = discovery mean daily kg", w)]:
        res = panel_fe_w(xo, rv.LAGS, ww)
        for v in c.ATT:
            rows.append(tost_row(res, rv.lag_cols(v), dfree, {"spec": lab, "attention": v, "n_obs": int(res.nobs)}))
    out = pd.DataFrame(rows)
    out["weight_min_kg"], out["weight_median_kg"], out["weight_max_kg"] = wk.min(), wk.median(), wk.max()
    out["top5_series_weight_share"] = float(wk.sort_values(ascending=False).head(5).sum() / wk.sum())
    return out


def main() -> None:
    a, sd = c.attention_both()
    x = rv.price_x(a, sd)
    xo = x[~c.in_event_window(x.date)].reset_index(drop=True)
    t1 = lags_table(xo); rv.save(t1, "R7a_H4_lag_coefs")
    t2 = firm_fe(); rv.save(t2, "R7b_firm_fe")
    t3 = weighted(xo); rv.save(t3, "R7c_H4_volume_weighted")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for t in (t1, t2, t3):
        print(t.to_string(index=False)); print()


if __name__ == "__main__":
    main()
