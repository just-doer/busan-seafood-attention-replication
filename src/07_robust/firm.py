"""07_robust 기업 경로 강건성 (TASK_07 ⑤ 기업, ⑥b, ⑦, ⑧ 기업). 모두 보조 분석: 사전등록 판정을 바꾸지 않는다. 확인 표본 2023–2025.

기준은 06 firm: 사건연구 포트폴리오 CAR(H2a·H5a), 일별 AR 패널 OLS + 날짜 군집(H2b 주효과, H2c 관심×연근해양식,
H3 관심×S, H5b 사건 창 밖 주효과, H6 관심×표준화 로그 자산). 순열 p는 다시 계산하지 않는다 (군집 p와 Holm만).
  ⑤ T44 n_news: 뉴스 관심을 n_news(전체 기사) 기반 비정상 관심으로 바꾼다 (사건연구는 관심을 쓰지 않아 제외).
  ⑥b T46 가짜 사건일: 확인 표본 거래일 중 실제 사건일 ±14 달력일 밖이고 추정창 [−250,−30]·CAR 창이 다 있는 날에서
       1,000개를 복원 추출(seed)해 같은 방식의 포트폴리오 CAR 분포를 만들고, 실제 CAR의 위치(분위·경험적 양측 p)를 본다.
  ⑦ T47 기업 표본: 동원산업(지주회사) 제외, 동원F&B 제외, 시장지수를 모두 KOSPI로.
       주 명세가 이미 코스닥 상장사(신라에스지)에 KOSDAQ 지수를 쓰므로, 지수 점검은 반대 방향(전부 KOSPI)으로 한다.
  ⑧ T48(기업 부분) H3를 일일 브리핑 기간과 주간 기간으로 나눠 따로 추정.

산출: output/robust/T44_nnews_all_firm, T46, T46b, T47, T48_H3_by_briefing_regime_firm. 실행: python -m src.07_robust.firm
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

rc = importlib.import_module("src.07_robust.common")
c = rc.c
f06 = importlib.import_module("src.06_confirm.firm")
E0, E1 = c.C["event_est_window"]
WINDOWS = c.C["car_windows"]


def daily_x(f: pd.DataFrame, a: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    _, ar = c.firm_panel(f)
    x = f06.build(ar, a, sd)
    mu, sdl = c.discovery_logassets_moments()
    x["la"] = (x.log_assets - mu) / sdl
    return x.merge(c.trust_days("regular"), on="date", how="left").fillna({"S": 0})


def panel_tests(x: pd.DataFrame, check: str, tests=("H2b", "H2c", "H3", "H5b", "H6")) -> list[dict]:
    rows = []
    g = x.date.dt.strftime("%Y%m%d").astype(int).to_numpy()
    y = x.ar.to_numpy()
    out = ~c.in_event_window(x.date)
    for att in c.REG_ATT:
        z = x[att].to_numpy()
        base = {"check": check, "attention": att, "n": len(x), "n_firms": int(x.stock_code.nunique())}
        if "H2b" in tests:
            b, se, p = rc.ols_p(y, pd.DataFrame({"z": z}), g, "z")
            rows.append({**base, "test": "H2b_main_effect", "coef": b, "se": se, "p_cluster": p})
        if "H5b" in tests:
            b, se, p = rc.ols_p(y[out], pd.DataFrame({"z": z[out]}), g[out], "z")
            rows.append({**base, "n": int(out.sum()), "test": "H5b_outside_windows", "coef": b, "se": se, "p_cluster": p})
        if "H2c" in tests:
            sv = c.share01(x.sh_coastal)
            b, se, p = rc.ols_p(y, pd.DataFrame({"z": z, "share": sv, "zx": z * sv}), g, "zx")
            rows.append({**base, "test": "H2c_x_coastal_share", "coef": b, "se": se, "p_cluster": p})
        if "H3" in tests:
            S = x.S.to_numpy()
            r = c.ols_cluster(y, pd.DataFrame({"z": z, "S": S, "zx": z * S}), g)
            rows.append({**base, "test": "H3_x_S", "coef": float(r.params["zx"]), "se": float(r.bse["zx"]),
                         "p_cluster": float(r.pvalues["zx"]), "base_b_S0": float(r.params["z"]),
                         "n_signal_dates": int(x.loc[x.S == 1, "date"].nunique())})
        if "H6" in tests:
            la = x.la.to_numpy()
            b, se, p = rc.ols_p(y, pd.DataFrame({"z": z, "la": la, "zx": z * la}), g, "zx")
            rows.append({**base, "test": "H6_x_logassets", "coef": b, "se": se, "p_cluster": p,
                         "primary": att == "abn_news_cum7"})
    t = pd.DataFrame(rows)
    for test in t.test.unique():
        m = t.test == test
        t.loc[m, "p_holm"] = c.holm(t.loc[m, "p_cluster"].tolist())
    return t.to_dict("records")


def event_rows(f: pd.DataFrame, check: str) -> list[dict]:
    port, _, _ = f06.event_study(f)
    return [{"check": check, "test": "H2a_event_portfolio_CAR", "attention": f"{r.event} {r.window}", "n": r.n_firms,
             "n_firms": r.n_firms, "coef": r.car_portfolio, "se": r.sigma_p_daily * np.sqrt(int(r.window.strip('[]').split(',')[1]) -
                                                                                        int(r.window.strip('[]').split(',')[0]) + 1),
             "p_cluster": r.p_portfolio} for r in port.itertuples()]


# ---------------------------------------------------------------- ⑥b 가짜 사건일

def car_all_dates(f: pd.DataFrame, dates: np.ndarray) -> pd.DataFrame:
    """각 날짜를 사건일로 둔 동일가중 포트폴리오 CAR (06 event_study와 같은 방식: 기업별 [−250,−30] 시장모형)."""
    lo = min(w[0] for w in WINDOWS)
    hi = max(w[1] for w in WINDOWS)
    per_firm = {}
    for sc, g in f.groupby("stock_code"):
        g = g.dropna(subset=["ret", "mkt_ret"]).sort_values("date").reset_index(drop=True)
        d = g.date.to_numpy()
        ret, mkt = g.ret.to_numpy(), g.mkt_ret.to_numpy()
        res = {}
        for ev in dates:
            i0 = int(np.searchsorted(d, ev))
            if i0 + E0 < 0 or i0 + hi >= len(g):
                res[ev] = None
                continue
            est = slice(i0 + E0, i0 + E1 + 1)
            al, be = rc.market_model_resid(ret[est], mkt[est])
            ar = ret[i0 + lo:i0 + hi + 1] - al - be * mkt[i0 + lo:i0 + hi + 1]
            res[ev] = {f"[{w0},{w1}]": float(ar[w0 - lo:w1 - lo + 1].sum()) for w0, w1 in WINDOWS}
        per_firm[sc] = res
    rows = []
    for ev in dates:
        vals = [per_firm[sc][ev] for sc in per_firm]
        if any(v is None for v in vals):
            continue
        rows.append({"date": pd.Timestamp(ev), **{k: float(np.mean([v[k] for v in vals])) for k in vals[0]}})
    return pd.DataFrame(rows)


def pseudo_events(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    conf = f[f.date >= c.split_date()]
    cnt = conf.dropna(subset=["ret", "mkt_ret"]).groupby("date").stock_code.nunique()
    days = cnt[cnt == f.stock_code.nunique()].index
    far = np.ones(len(days), dtype=bool)
    for e in c.EVENTS:
        far &= np.abs((days - e).days) > 14
    cand = days[far].to_numpy()
    cars = car_all_dates(f, cand)
    actual = car_all_dates(f, np.array([np.datetime64(e) for e in c.EVENTS]))
    t25 = pd.read_csv(c.OUT / "T25_event_study_portfolio_CAR.csv")
    for e, (_, row) in zip(c.EVENTS, actual.iterrows()):
        for w0, w1 in WINDOWS:
            ref = t25[(t25.event == str(e.date())) & (t25.window == f"[{w0},{w1}]")].car_portfolio.iloc[0]
            assert abs(row[f"[{w0},{w1}]"] - ref) < 1e-10, "실제 CAR이 T25와 다름"
    rng = np.random.default_rng(c.SEED)
    idx = rng.integers(0, len(cars), size=rc.R["n_pseudo_events"])
    draws = cars.iloc[idx].reset_index(drop=True)
    draws.insert(0, "draw", np.arange(1, len(draws) + 1))
    rows = []
    for e, (_, arow) in zip(c.EVENTS, actual.iterrows()):
        for w0, w1 in WINDOWS:
            k = f"[{w0},{w1}]"
            v, nul = float(arow[k]), draws[k].to_numpy()
            m = nul.mean()
            rows.append({"check": "6b_placebo_pseudo_events", "event": str(e.date()), "window": k, "actual_car": v,
                         "pseudo_mean": m, "pseudo_sd": float(nul.std(ddof=1)),
                         "pseudo_p05": float(np.quantile(nul, 0.05)), "pseudo_p95": float(np.quantile(nul, 0.95)),
                         "share_pseudo_le_actual": float((nul <= v).mean()),
                         "p_empirical_two_sided": float(((np.abs(nul - m) >= abs(v - m)).sum() + 1) / (len(nul) + 1)),
                         "n_draws": len(nul), "n_candidate_dates": len(cars),
                         "candidate_range": f"{cars.date.min().date()}~{cars.date.max().date()}"})
    return pd.DataFrame(rows), draws


def main() -> None:
    pd.set_option("display.width", 220)
    f = c.firm_returns()
    a, sd = c.attention_both()
    x = daily_x(f, a, sd)

    # 기준 (06 재계산, 군집 p 일치 확인용)
    base = event_rows(f, "0_baseline(06 재계산)") + panel_tests(x, "0_baseline(06 재계산)")
    t28 = pd.read_csv(c.OUT / "T28_firm_attention_main.csv")
    chk = pd.DataFrame(base)
    chk = chk[chk.test == "H2b_main_effect"].set_index("attention").coef
    ref = t28[t28["sample"] == "full"].set_index("attention").b
    assert np.allclose(chk.loc[ref.index], ref, atol=1e-12), "기준 재계산이 T28과 다름"

    # ⑤ n_news
    an, sdn = rc.attention_nnews_all()
    xn = daily_x(f, an, sdn)
    t44 = pd.DataFrame(panel_tests(xn, "5_news_n_news_all"))
    t44 = t44[t44.attention.str.startswith("abn_news")]
    rc.save(t44, "T44_nnews_all_firm")

    # ⑥b 가짜 사건일
    t46, draws = pseudo_events(f)
    rc.save(t46, "T46_placebo_pseudo_events")
    rc.save(draws, "T46b_pseudo_event_CAR_draws")

    # ⑦ 기업 표본·지수
    rows = list(base)
    for label, g in [("7a_excl_dongwon_industries(holding)", f[f.stock_code != rc.R["holding_code"]]),
                     ("7b_excl_dongwon_fb", f[f.stock_code != rc.R["dongwon_fb_code"]]),
                     ("7c_all_firms_KOSPI_index", rc.kospi_only(f))]:
        g = g.reset_index(drop=True)
        rows += event_rows(g, label) + panel_tests(daily_x(g, a, sd), label)
    t47 = pd.DataFrame(rows)
    rc.save(t47, "T47_firm_sample_index")

    # ⑧ H3 기업: 일일 / 주간 브리핑 기간
    sw = c.weekly_switch_date()
    t = pd.read_csv(c.ROOT / "inputs" / "trust_signals.csv")
    first = pd.Timestamp(t[t.release_type == "regular_briefing"].date.dropna().min())
    rows = []
    for name, m in [(f"daily_briefing_period({first.date()}~{(sw - pd.Timedelta(days=1)).date()})", (x.date >= first) & (x.date < sw)),
                    (f"weekly_briefing_period({sw.date()}~)", x.date >= sw)]:
        rows += panel_tests(x[m].reset_index(drop=True), name, tests=("H3",))
    t48 = pd.DataFrame(rows)
    rc.save(t48, "T48_H3_by_briefing_regime_firm")

    print("[⑤ n_news 기업]\n", t44[["test", "attention", "coef", "se", "p_cluster", "p_holm"]].to_string(index=False))
    print("\n[⑥b 가짜 사건일]\n", t46.drop(columns=["check"]).to_string(index=False))
    show = t47[(t47.test == "H2a_event_portfolio_CAR") | t47.attention.isin(["abn_search_l0", "abn_news_cum7"])]
    print("\n[⑦ 기업 표본·지수]\n", show[["check", "test", "attention", "n_firms", "coef", "se", "p_cluster", "p_holm"]].to_string(index=False))
    print("\n[⑧ H3 기업 기간별]\n", t48[["check", "attention", "coef", "se", "p_cluster", "p_holm", "base_b_S0", "n_signal_dates", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
