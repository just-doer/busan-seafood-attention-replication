"""R4. 기업 사건연구 보완 (사후 탐색 분석).

06 firm.py 사건연구와 같은 방법: 기업별 시장모형(OLS ret ~ mkt_ret), 11개사 동일가중 포트폴리오 AR,
CAR [−1,+1]·[0,+5], t = CAR / (σ_p·√L), σ_p = 추정창 포트폴리오 AR의 SD, 자유도 = 추정창 일수 − 1.
1) 사건일 2023-08-22 (연구자 지정: 일본 총리 방류일 발표) 추가. 추정창은 기존과 같이 사건일 기준 거래일 [−250, −30].
2) 기존 추정창이 2023-06-01~08-31(관심 급증기)과 겹치는지 표로 확인. 대안 추정창: 2023-05-31 이전 마지막 거래일에서
   끝나는 같은 길이(221 거래일)의 창으로 세 사건(2023-07-04, 08-22, 08-24) CAR을 다시 계산.
3) 대안 추정창 시장모형으로 2023-06-01~09-30 포트폴리오 일별 AR과 누적 AR(6/1부터) 그림, 8/22~8/25 일별 값 표.
사건일에 거래가 없으면 다음 거래일 (06과 같음).
산출: results/revision/R4a_event_CAR.csv, R4b_est_window_overlap.csv, R4c_daily_AR_jun_sep2023.csv,
      R4d_daily_AR_aug22_25.csv, R4_portfolio_AR_2023.png
실행: python -m src.09_revision.r4_event_study
"""
from __future__ import annotations

import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

rv = importlib.import_module("src.09_revision.common")
c = rv.c
E0, E1 = c.C["event_est_window"]
EST_LEN = E1 - E0 + 1
WINDOWS = c.C["car_windows"]
EVENTS = {"2023-07-04": "IAEA report (registered)", "2023-08-22": "Japan PM announces start date (added, post hoc)",
          "2023-08-24": "Discharge starts (registered)"}
SPIKE = (pd.Timestamp("2023-06-01"), pd.Timestamp("2023-08-31"))
ALT_END = pd.Timestamp("2023-05-31")


def fit(est: pd.DataFrame):
    return sm.OLS(est.ret, sm.add_constant(est.mkt_ret)).fit()


def run(f: pd.DataFrame, rule: str):
    port, overlap = [], []
    for ev_s, ev_lab in EVENTS.items():
        ev = pd.Timestamp(ev_s)
        ar_est, ar_win = {}, {}
        for sc, g in f.groupby("stock_code"):
            g = g.dropna(subset=["ret", "mkt_ret"]).reset_index(drop=True)
            i0 = g.index[g.date >= ev][0]
            if rule == "relative [-250,-30]":
                est = g.iloc[i0 + E0:i0 + E1 + 1]
            else:
                j = g.index[g.date <= ALT_END][-1]
                est = g.iloc[j - EST_LEN + 1:j + 1]
            res = fit(est)
            overlap.append({"rule": rule, "event": ev_s, "stock_code": sc, "est_start": est.date.iloc[0].date(),
                            "est_end": est.date.iloc[-1].date(), "n_est": int(res.nobs),
                            "days_in_2023-06-01_08-31": int(((est.date >= SPIKE[0]) & (est.date <= SPIKE[1])).sum()),
                            "event_trading_day": g.date.iloc[i0].date()})
            ar_est[sc] = pd.Series(res.resid.to_numpy())
            lo, hi = min(w[0] for w in WINDOWS), max(w[1] for w in WINDOWS)
            win = g.iloc[i0 + lo:i0 + hi + 1]
            ar_win[sc] = pd.Series((win.ret - res.params["const"] - res.params["mkt_ret"] * win.mkt_ret).to_numpy(),
                                   index=range(lo, lo + len(win)))
        pe = pd.DataFrame(ar_est).mean(axis=1)
        pw = pd.DataFrame(ar_win).mean(axis=1)
        sig = float(pe.std(ddof=1))
        dfree = int(pe.notna().sum()) - 1
        for w0, w1 in WINDOWS:
            s = pw.loc[w0:w1]
            car = float(s.sum())
            t = car / (sig * np.sqrt(len(s)))
            port.append({"rule": rule, "event": ev_s, "event_label": ev_lab, "window": f"[{w0},{w1}]",
                         "n_firms": len(ar_win), "car_portfolio": car, "sigma_p_daily": sig, "t": t,
                         "p": float(2 * stats.t.sf(abs(t), dfree)), "df": dfree})
    return pd.DataFrame(port), pd.DataFrame(overlap)


def daily_path(f: pd.DataFrame) -> pd.DataFrame:
    """대안 추정창(2023-05-31까지 221 거래일) 시장모형으로 2023-06-01~09-30 기업 AR → 동일가중 포트폴리오."""
    ars = []
    for sc, g in f.groupby("stock_code"):
        g = g.dropna(subset=["ret", "mkt_ret"]).reset_index(drop=True)
        j = g.index[g.date <= ALT_END][-1]
        res = fit(g.iloc[j - EST_LEN + 1:j + 1])
        w = g[(g.date >= "2023-06-01") & (g.date <= "2023-09-30")]
        ars.append(pd.DataFrame({"date": w.date, "stock_code": sc,
                                 "ar": w.ret - res.params["const"] - res.params["mkt_ret"] * w.mkt_ret}))
    a = pd.concat(ars)
    p = a.groupby("date").agg(portfolio_ar=("ar", "mean"), n_firms=("ar", "size")).reset_index()
    p["cum_ar_from_jun1"] = p.portfolio_ar.cumsum()
    return p


def main() -> None:
    f = c.firm_returns()
    p1, o1 = run(f, "relative [-250,-30]")
    p2, o2 = run(f, "ends by 2023-05-31 (221 days)")
    port = pd.concat([p1, p2], ignore_index=True)
    ov = pd.concat([o1, o2], ignore_index=True)
    ov_sum = (ov.groupby(["rule", "event"]).agg(est_start=("est_start", "min"), est_end=("est_end", "max"),
                                               n_est_min=("n_est", "min"), event_trading_day=("event_trading_day", "first"),
                                               max_days_in_spike=("days_in_2023-06-01_08-31", "max")).reset_index())
    ov_sum["overlaps_2023-06_08"] = ov_sum.max_days_in_spike > 0
    f1 = rv.save(port, "R4a_event_CAR")
    f2 = rv.save(ov_sum, "R4b_est_window_overlap")

    d = daily_path(f)
    f3 = rv.save(d, "R4c_daily_AR_jun_sep2023")
    tab = d[(d.date >= "2023-08-22") & (d.date <= "2023-08-25")].copy()
    sig = float(p2[p2.event == "2023-08-24"].sigma_p_daily.iloc[0])
    tab["t_daily (AR / sigma_p, alt window)"] = tab.portfolio_ar / sig
    f4 = rv.save(tab, "R4d_daily_AR_aug22_25")

    import matplotlib.dates as mdates
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax.bar(d.date, d.portfolio_ar, color="0.55", width=0.8)
    ax.set_ylabel("Daily portfolio AR")
    ax2.plot(d.date, d.cum_ar_from_jun1, color="black", lw=1.6)
    ax2.set_ylabel("Cumulative AR from 1 June")
    for a_ in (ax, ax2):
        a_.axhline(0, color="0.4", lw=0.6)
        for e in EVENTS:
            a_.axvline(pd.Timestamp(e), color="0.2", ls="--", lw=0.9)
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("Post hoc: equally weighted portfolio of 11 firms, Jun–Sep 2023\n"
                 "market model estimated on 221 trading days to 31 May 2023; dashed lines: 4 Jul, 22 Aug, 24 Aug",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(rv.OUT / "R4_portfolio_AR_2023.png", dpi=200)
    pd.set_option("display.width", 220)
    print(port.to_string(index=False))
    print(ov_sum.to_string(index=False))
    print(tab.to_string(index=False))
    print("saved:", f1, f2, f3, f4, "R4_portfolio_AR_2023.png")


if __name__ == "__main__":
    main()
