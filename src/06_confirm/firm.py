"""06_confirm 기업 경로: H2, H3(기업), H5, H6. 정의는 logs/deviations.md "사전등록 보완(결과 확인 전)" §C·§D·§F·§G.

사건연구 (H2a·H5a): 사건일 2023-07-04, 2023-08-24. 기업별 시장모형을 사건일 기준 거래일 [−250, −30]으로 추정,
  CAR [−1,+1]·[0,+5]. 주 검정: 11개사 동일가중 포트폴리오 CAR, t = CAR / (σ_p·√L), σ_p = 추정창 포트폴리오 AR의 SD
  (기업 간 상관을 반영하는 Brown–Warner 방식), 자유도 = 추정창 일수 − 1. 보조: 기업 CAR 횡단면 t.
일별 AR 패널 (H2b·H2c·H3·H5b·H6): 기업별 시장모형을 2021–2022로 추정해 2023–2025 AR (발견 단계의 '앞 2년 추정' 구조).
  관심 z = 관심 / 발견 SD (누적은 ×√7), 회귀는 05 firm_b와 같은 단순 OLS + 날짜 군집 SE, 보조로 날짜 셔플 순열 p (500회).
  H2b: AR = a + b·z (변수 6개 각각). b < 0, Holm(6) p < 0.05 인 변수가 있으면 지지.
  H2c: AR = a + b·z + c·share + d·z×share. 국내 생물 = 연근해양식 비중(sh_coastal). d < 0, Holm(6) p < 0.05 인 변수가 있으면 지지.
  H3(기업): AR = a + b·z + e·S + g·z×S. g > 0, Holm(6) p < 0.05 이고 같은 변수의 b < 0 → 지지.
  H5b: 사건 창(각 ±7 달력일) 밖 행으로 AR = a + b·z. Holm(6) p가 모두 ≥ 0.05 이면 '관계 없음' 성립.
  H3 보조: 별도 발표(adhoc 3건) 발표일~6일 뒤 7일 창 A_t로 같은 회귀.
  H6: AR = a + b·z + c·la + d·z×la, z = abn_news_cum7, la = 표준화 로그 자산(발견 표본 평균·SD). d > 0, p < 0.05 → 지지.

산출: output/confirm/T25–T31. 실행: python -m src.06_confirm.firm
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

c = importlib.import_module("src.06_confirm.common")
ALPHA = c.C["alpha"]
E0, E1 = c.C["event_est_window"]


# ---------------------------------------------------------------- 사건연구

def event_study(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    port_rows, firm_rows, beta_rows = [], [], []
    for ev in c.EVENTS:
        ar_est, ar_win = {}, {}
        for sc, g in f.groupby("stock_code"):
            g = g.dropna(subset=["ret", "mkt_ret"]).reset_index(drop=True)
            pos = g.index[g.date >= ev]
            if len(pos) == 0 or pos[0] + E0 < 0:
                raise RuntimeError(f"{sc}: 사건일 {ev.date()} 추정창 자료 부족")
            i0 = pos[0]
            if g.date.iloc[i0] != ev:
                print(f"   {g.name.iloc[0]}: 사건일 {ev.date()} 거래 없음 → 다음 거래일 {g.date.iloc[i0].date()}")
            est = g.iloc[i0 + E0:i0 + E1 + 1]
            res = sm.OLS(est.ret, sm.add_constant(est.mkt_ret)).fit()
            beta_rows.append({"event": str(ev.date()), "stock_code": sc, "name": g.name.iloc[0], "n_est": int(res.nobs),
                              "est_start": str(est.date.iloc[0].date()), "est_end": str(est.date.iloc[-1].date()),
                              "alpha": res.params["const"], "beta": res.params["mkt_ret"], "resid_sd": float(np.sqrt(res.scale))})
            ar_est[sc] = pd.Series(res.resid.to_numpy(), index=range(E0, E1 + 1)[:len(est)])
            lo = min(w[0] for w in c.C["car_windows"])
            hi = max(w[1] for w in c.C["car_windows"])
            win = g.iloc[i0 + lo:i0 + hi + 1]
            ar = win.ret - res.params["const"] - res.params["mkt_ret"] * win.mkt_ret
            ar_win[sc] = pd.Series(ar.to_numpy(), index=range(lo, lo + len(win)))
            for w0, w1 in c.C["car_windows"]:
                s = ar_win[sc].loc[w0:w1]
                L_ = len(s)
                firm_rows.append({"event": str(ev.date()), "window": f"[{w0},{w1}]", "stock_code": sc, "name": g.name.iloc[0],
                                  "car": float(s.sum()), "n_days": L_,
                                  "t_firm": float(s.sum() / (np.sqrt(res.scale) * np.sqrt(L_)))})
        E = pd.DataFrame(ar_est)
        W = pd.DataFrame(ar_win)
        pe = E.mean(axis=1)
        pw = W.mean(axis=1)
        sig = float(pe.std(ddof=1))
        dfree = int(pe.notna().sum()) - 1
        for w0, w1 in c.C["car_windows"]:
            s = pw.loc[w0:w1]
            car = float(s.sum())
            t = car / (sig * np.sqrt(len(s)))
            fc = pd.DataFrame([r for r in firm_rows if r["event"] == str(ev.date()) and r["window"] == f"[{w0},{w1}]"]).car
            tcs = float(fc.mean() / (fc.std(ddof=1) / np.sqrt(len(fc))))
            port_rows.append({"event": str(ev.date()), "window": f"[{w0},{w1}]", "n_firms": int(W.shape[1]),
                              "car_portfolio": car, "sigma_p_daily": sig, "t_portfolio": t,
                              "p_portfolio": float(2 * stats.t.sf(abs(t), dfree)), "df": dfree,
                              "mean_firm_car": float(fc.mean()), "t_cross_section": tcs,
                              "p_cross_section": float(2 * stats.t.sf(abs(tcs), len(fc) - 1)),
                              "n_negative_firms": int((fc < 0).sum())})
    return pd.DataFrame(port_rows), pd.DataFrame(firm_rows), pd.DataFrame(beta_rows)


# ---------------------------------------------------------------- 일별 AR 패널

def build(ar: pd.DataFrame, a: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    af, acols = c.attention_features(a, sd)
    x = ar.merge(af, on="date", how="left", validate="many_to_one")
    assert x[acols].notna().all().all()
    return x.sort_values(["date", "stock_code"]).reset_index(drop=True)


def coef_lstsq(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def perm_p(obs: float, null: np.ndarray, side: str = "two") -> float:
    if side == "two":
        return float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null)))
    if side == "neg":
        return float((1 + (null <= obs).sum()) / (1 + len(null)))
    return float((1 + (null >= obs).sum()) / (1 + len(null)))


def main() -> None:
    out = c.out_dir()
    pd.set_option("display.width", 220)
    f = c.firm_returns()
    print(f"[기업] 기업 {f.stock_code.nunique()}개, 행 {len(f):,} (2019–2025)")

    # 1. 사건연구
    port, firm_car, ev_beta = event_study(f)
    c.save(port, "T25_event_study_portfolio_CAR")
    c.save(firm_car, "T26_event_study_firm_CAR")
    c.save(ev_beta, "T26b_event_study_market_model")

    # 2. 일별 AR 패널
    betas, ar = c.firm_panel(f)
    c.save(betas, "T27_market_model_2021_2022")
    a, sd = c.attention_both()
    x = build(ar, a, sd)
    mu, sdl = c.discovery_logassets_moments()
    x["la"] = (x.log_assets - mu) / sdl
    s = c.trust_days("regular")
    x = x.merge(s, on="date", how="left").fillna({"S": 0})
    x["A7"] = c.adhoc_window(x.date)
    groups = x.date.dt.strftime("%Y%m%d").astype(int).to_numpy()
    y = x.ar.to_numpy()
    outside = ~c.in_event_window(x.date)
    print(f"[기업] AR 패널 {len(x):,} 기업-일 ({x.date.min().date()} ~ {x.date.max().date()}), 사건 창 밖 {outside.sum():,}; "
          f"log_assets 표준화(발견) 평균 {mu:.4f} SD {sdl:.4f}")

    rng = np.random.default_rng(c.SEED)
    conf_dates = (a.date >= c.split_date()).to_numpy()
    out_dates = conf_dates & ~c.in_event_window(a.date)
    N = c.C["n_perm_regression"]
    perms_all = [build(ar, c.shuffle_dates(a, rng, conf_dates), sd).merge(s, on="date", how="left").fillna({"S": 0}) for _ in range(N)]
    perms_out = [build(ar, c.shuffle_dates(a, rng, out_dates), sd) for _ in range(N)]
    for xp in perms_all + perms_out:
        assert (xp.stock_code.to_numpy() == x.stock_code.to_numpy()).all() and (xp.date.to_numpy() == x.date.to_numpy()).all()
    xo = x[outside].reset_index(drop=True)
    po = [xp[outside].reset_index(drop=True) for xp in perms_out]

    main_rows, share_rows, s_rows, size_rows = [], [], [], []
    for att in c.REG_ATT:
        z = x[att].to_numpy()
        # H2b / H5b
        for label, xx, pp in [("full", x, perms_all), ("outside_event_windows", xo, po)]:
            r = c.ols_cluster(xx.ar.to_numpy(), pd.DataFrame({"z": xx[att].to_numpy()}),
                              xx.date.dt.strftime("%Y%m%d").astype(int).to_numpy())
            null = np.array([coef_lstsq(xx.ar.to_numpy(), [xp[att].to_numpy()])[1] for xp in pp])
            main_rows.append({"sample": label, "attention": att, "n": int(r.nobs), "b": r.params["z"], "se": r.bse["z"],
                              "p_cluster": r.pvalues["z"], "p_perm": perm_p(r.params["z"], null)})
        # H2c
        for sh, nm in c.SHARES.items():
            sv = c.share01(x[sh])
            r = c.ols_cluster(y, pd.DataFrame({"z": z, "share": sv, "z_x_share": z * sv}), groups)
            null = np.array([coef_lstsq(y, [xp[att].to_numpy(), sv, xp[att].to_numpy() * sv])[3] for xp in perms_all])
            share_rows.append({"attention": att, "share": sh, "share_name": nm, "n": int(r.nobs), "b_z": r.params["z"],
                               "d_interaction": r.params["z_x_share"], "se_interaction": r.bse["z_x_share"],
                               "p_cluster": r.pvalues["z_x_share"], "p_perm": perm_p(r.params["z_x_share"], null)})
        # H3 (기업)
        S = x.S.to_numpy()
        r = c.ols_cluster(y, pd.DataFrame({"z": z, "S": S, "z_x_S": z * S}), groups)
        null = np.array([coef_lstsq(y, [xp[att].to_numpy(), xp.S.to_numpy(), xp[att].to_numpy() * xp.S.to_numpy()])[3]
                         for xp in perms_all])
        s_rows.append({"signal": "S (정례 브리핑, 주 지표)", "attention": att, "n": int(r.nobs),
                       "n_signal_dates": int(x.loc[x.S == 1, "date"].nunique()),
                       "b_z_S0": r.params["z"], "se_b_z_S0": r.bse["z"], "p_b_z_S0": r.pvalues["z"],
                       "g_z_x_S": r.params["z_x_S"], "se_g": r.bse["z_x_S"], "p_cluster": r.pvalues["z_x_S"],
                       "p_perm": perm_p(r.params["z_x_S"], null)})
        # H3 보조: 별도 발표 7일 창
        A = x.A7.to_numpy()
        r = c.ols_cluster(y, pd.DataFrame({"z": z, "S": A, "z_x_S": z * A}), groups)
        null = np.array([coef_lstsq(y, [xp[att].to_numpy(), A, xp[att].to_numpy() * A])[3] for xp in perms_all])
        s_rows.append({"signal": "A7 (별도 발표 7일 창, 보조)", "attention": att, "n": int(r.nobs),
                       "n_signal_dates": int(x.loc[x.A7 == 1, "date"].nunique()),
                       "b_z_S0": r.params["z"], "se_b_z_S0": r.bse["z"], "p_b_z_S0": r.pvalues["z"],
                       "g_z_x_S": r.params["z_x_S"], "se_g": r.bse["z_x_S"], "p_cluster": r.pvalues["z_x_S"],
                       "p_perm": perm_p(r.params["z_x_S"], null)})
        # H6 (및 다른 관심 변수 보조)
        la = x.la.to_numpy()
        r = c.ols_cluster(y, pd.DataFrame({"z": z, "la": la, "z_x_la": z * la}), groups)
        null = np.array([coef_lstsq(y, [xp[att].to_numpy(), la, xp[att].to_numpy() * la])[3] for xp in perms_all])
        size_rows.append({"attention": att, "n": int(r.nobs), "b_z": r.params["z"], "d_z_x_logassets": r.params["z_x_la"],
                          "se": r.bse["z_x_la"], "p_cluster": r.pvalues["z_x_la"], "p_perm": perm_p(r.params["z_x_la"], null),
                          "primary_H6": att == "abn_news_cum7"})

    t28 = pd.DataFrame(main_rows)
    for lab in ("full", "outside_event_windows"):
        m = t28["sample"] == lab
        t28.loc[m, "p_holm"] = c.holm(t28.loc[m, "p_cluster"].tolist())
    t29 = pd.DataFrame(share_rows)
    m = t29.share == "sh_coastal"
    t29.loc[m, "p_holm_coastal"] = c.holm(t29.loc[m, "p_cluster"].tolist())
    t30 = pd.DataFrame(s_rows)
    for sig in t30.signal.unique():
        m = t30.signal == sig
        t30.loc[m, "p_holm"] = c.holm(t30.loc[m, "p_cluster"].tolist())
    t31 = pd.DataFrame(size_rows)
    c.save(t28, "T28_firm_attention_main")
    c.save(t29, "T29_firm_attention_x_share")
    c.save(t30, "T30_H3_firm_trust_interaction")
    c.save(t31, "T31_H6_attention_x_logassets")

    print("\n[사건연구 포트폴리오 CAR]\n", port.to_string(index=False))
    print("\n[관심 주효과 H2b·H5b]\n", t28.to_string(index=False))
    print("\n[관심×연근해양식 H2c]\n", t29[t29.share == "sh_coastal"].to_string(index=False))
    print("\n[H3 기업]\n", t30.to_string(index=False))
    print("\n[H6]\n", t31.to_string(index=False))


if __name__ == "__main__":
    main()
