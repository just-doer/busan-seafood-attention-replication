"""R4 위약(placebo) 검정 (사후 탐색 분석).

2021-07-01~2022-12-31의 모든 거래일을 가짜 사건일로 두고, R4·06 firm.py와 같은 방법으로 포트폴리오 CAR[−1,+1]을 계산한다.
  - 기업별 시장모형(ret ~ mkt_ret)을 가짜 사건일 기준 거래일 [−250, −30]으로 추정
  - 11개사 동일가중 포트폴리오 AR, CAR = 3일 합, t = CAR / (σ_p·√3)
2021-04-06~2021-04-20(방류 결정 2021-04-13 전후)은 분포에서 뺀다: CAR 창 [−1,+1]의 거래일이 이 구간에 닿는 가짜 사건일을 뺀다.
  (가짜 사건일 범위가 2021-07-01부터라 이 규칙으로 빠지는 날은 없다. 추정창에 이 구간이 들어가는 가짜 사건일 수는 따로 적는다.)
비교: 2023-08-22 CAR[−1,+1] (R4a, 기존 추정창). 경험적 양측 p = (#{|CAR_placebo| ≥ |CAR_0822|} + 1) / (N + 1).
t 통계 기준 p도 같이 보고한다. 가짜 사건 창이 서로 겹쳐 관측치가 독립이 아니다.
산출: results/revision/R4e_placebo_CAR_dist.csv, R4f_placebo_pvalue.csv, R4_placebo_hist.png
실행: python -m src.09_revision.r4_placebo
"""
from __future__ import annotations

import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rv = importlib.import_module("src.09_revision.common")
c = rv.c
E0, E1 = c.C["event_est_window"]
P0, P1 = pd.Timestamp("2021-07-01"), pd.Timestamp("2022-12-31")
EX0, EX1 = pd.Timestamp("2021-04-06"), pd.Timestamp("2021-04-20")
TARGET = pd.Timestamp("2023-08-22")


def firm_arrays(f: pd.DataFrame) -> dict:
    out = {}
    for sc, g in f.groupby("stock_code"):
        g = g.dropna(subset=["ret", "mkt_ret"]).sort_values("date").reset_index(drop=True)
        out[sc] = (g.date.to_numpy(), g.ret.to_numpy(), g.mkt_ret.to_numpy())
    return out


def car_at(arr: dict, ev: pd.Timestamp) -> dict:
    est_res, win_ar, est_dates_hit = {}, {}, False
    for sc, (d, r, m) in arr.items():
        i0 = int(np.searchsorted(d, np.datetime64(ev)))
        if i0 + E0 < 0 or i0 + 1 >= len(d):
            continue
        s = slice(i0 + E0, i0 + E1 + 1)
        X = np.column_stack([np.ones(E1 - E0 + 1), m[s]])
        b, *_ = np.linalg.lstsq(X, r[s], rcond=None)
        est_res[sc] = r[s] - X @ b
        w = slice(i0 - 1, i0 + 2)
        win_ar[sc] = r[w] - b[0] - b[1] * m[w]
        ed = d[s]
        est_dates_hit |= bool(((ed >= np.datetime64(EX0)) & (ed <= np.datetime64(EX1))).any())
        win_dates = d[w]
    pe = np.mean(np.vstack(list(est_res.values())), axis=0)
    pw = np.mean(np.vstack(list(win_ar.values())), axis=0)
    sig = pe.std(ddof=1)
    car = float(pw.sum())
    return {"car": car, "t": car / (sig * np.sqrt(3)), "sigma_p": sig, "n_firms": len(win_ar),
            "win_start": pd.Timestamp(win_dates[0]), "win_end": pd.Timestamp(win_dates[-1]), "est_includes_2021-04-06_20": est_dates_hit}


def main() -> None:
    f = c.firm_returns()
    arr = firm_arrays(f)
    tdays = np.unique(np.concatenate([v[0] for v in arr.values()]))
    tdays = pd.to_datetime(tdays)
    evs = tdays[(tdays >= P0) & (tdays <= P1)]
    rows = []
    for ev in evs:
        r = car_at(arr, ev)
        r["pseudo_event"] = ev.date()
        r["excluded_2021-04-06_20"] = bool((r["win_end"] >= EX0) and (r["win_start"] <= EX1))
        rows.append(r)
    D = pd.DataFrame(rows)
    D = D[["pseudo_event", "car", "t", "sigma_p", "n_firms", "win_start", "win_end", "excluded_2021-04-06_20", "est_includes_2021-04-06_20"]]
    rv.save(D, "R4e_placebo_CAR_dist")
    use = D[~D["excluded_2021-04-06_20"]]
    tgt = car_at(arr, TARGET)
    n = len(use)
    k_car = int((use.car.abs() >= abs(tgt["car"])).sum())
    k_t = int((use.t.abs() >= abs(tgt["t"])).sum())
    P = pd.DataFrame([{
        "event": "2023-08-22", "car_m1_p1": tgt["car"], "t": tgt["t"], "n_placebo_days": n,
        "n_excluded_2021-04-06_20": int(D["excluded_2021-04-06_20"].sum()),
        "n_placebo_est_window_includes_2021-04-06_20": int(use["est_includes_2021-04-06_20"].sum()),
        "placebo_car_mean": use.car.mean(), "placebo_car_sd": use.car.std(ddof=1),
        "placebo_car_p2.5": use.car.quantile(0.025), "placebo_car_p97.5": use.car.quantile(0.975),
        "placebo_car_max": use.car.max(), "placebo_car_min": use.car.min(),
        "n_abs_car_ge_target": k_car, "empirical_p_two_sided_car": (k_car + 1) / (n + 1),
        "n_abs_t_ge_target": k_t, "empirical_p_two_sided_t": (k_t + 1) / (n + 1)}])
    rv.save(P, "R4f_placebo_pvalue")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(use.car, bins=40, color="0.65", edgecolor="white")
    ax.axvline(tgt["car"], color="black", lw=1.5, ls="--")
    ax.text(tgt["car"], ax.get_ylim()[1] * 0.9, " 2023-08-22", fontsize=8, ha="left")
    ax.set_xlabel("Portfolio CAR[-1,+1], pseudo-event days 2021-07-01 to 2022-12-31")
    ax.set_ylabel("Number of days")
    ax.set_title(f"Post hoc placebo: {n} pseudo-event days; empirical two-sided p = {(k_car + 1) / (n + 1):.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(rv.OUT / "R4_placebo_hist.png", dpi=200)
    pd.set_option("display.width", 250)
    print(P.T.to_string())


if __name__ == "__main__":
    main()
