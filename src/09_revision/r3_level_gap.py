"""R3. 가격·물량 수준 변화 (사후 탐색 분석).

1) 주표본 116개 계열(main_set=Y 어종×어종상태)의 월별 값:
   - log 단가: 그 달 거래일 log(price_kg)의 평균 ("월평균 log 단가")
   - log 물량: log(그 달 위판물량 합계, kg)
2) 2019-01~2022-12만으로 계열별 OLS: y = 계열×달(1–12월) 고정효과 + 계열별 선형추세(월 지수).
3) 2023-01~2025-12 예측, gap = 실제 − 예측, 월별로 그 달 값이 있는 계열 평균.
   신뢰구간: 월 단위 블록 부트스트랩 1000회 (seed = config seed). 한 블록 = 한 달의 전 계열 잔차 묶음(계열 간 상관 보존).
   각 반복에서 학습 48개월 잔차 블록을 복원 추출해 y* = 적합값 + 잔차로 모형을 다시 추정하고,
   예측월에는 잔차 블록을 따로 복원 추출해 '변화 없음' 아래 gap 분포 gap* = e* − (예측* − 예측)을 만든다.
   95% CI = [gap − q97.5(gap*), gap − q2.5(gap*)] (예측구간 방식). 계열 단위로 같은 달 잔차를 함께 뽑는다.
4) 핵심: 2023-09~12 평균 gap과 95% CI. (참고로 2023-01~06, 2023-07~08, 2024, 2025 평균도.)
5) 그림: 월별 gap과 95% CI, 2023-07·2023-08 세로선.
산출: results/revision/R3a_monthly_gap.csv, R3b_gap_periods.csv, R3_level_gap.png
실행: python -m src.09_revision.r3_level_gap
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
B = 1000
COLS = ["date", "species_code", "state_code", "main_set", "kg", "price_kg"]


def monthly() -> pd.DataFrame:
    p = pd.concat([c.load("panel_species_daily", columns=COLS), c.load_confirm("panel_species_daily", columns=COLS)],
                  ignore_index=True)
    p = p[(p.main_set == "Y") & p.price_kg.notna() & (p.price_kg > 0) & (p.kg > 0)].copy()
    p["series"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    p["ym"] = p.date.dt.to_period("M")
    m = p.groupby(["series", "ym"]).agg(logp=("price_kg", lambda s: np.log(s).mean()), kg=("kg", "sum")).reset_index()
    m["logq"] = np.log(m.kg)
    assert m.series.nunique() == 116, m.series.nunique()
    return m


def design(months: pd.PeriodIndex, t0: pd.Period) -> np.ndarray:
    idx = np.array([(mm - t0).n for mm in months], dtype=float)
    D = np.zeros((len(months), 12))
    D[np.arange(len(months)), np.array([mm.month for mm in months]) - 1] = 1
    return np.column_stack([D, idx])


def gap_analysis(m: pd.DataFrame, y: str, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    train_m = pd.period_range("2019-01", "2022-12", freq="M")
    test_m = pd.period_range("2023-01", "2025-12", freq="M")
    Y = m.pivot(index="ym", columns="series", values=y).reindex(train_m.append(test_m))
    Ytr, Yte = Y.loc[train_m].to_numpy(), Y.loc[test_m].to_numpy()
    Xtr, Xte = design(train_m, train_m[0]), design(test_m, train_m[0])
    S = Y.shape[1]
    fit_tr = np.full_like(Ytr, np.nan)
    pred = np.full_like(Yte, np.nan)
    pinvs = []
    for j in range(S):
        ok = ~np.isnan(Ytr[:, j])
        P = np.linalg.pinv(Xtr[ok])
        b = P @ Ytr[ok, j]
        fit_tr[:, j] = Xtr @ b
        pred[:, j] = Xte @ b
        pinvs.append((ok, P))
    R = Ytr - fit_tr  # 학습 잔차 (결측은 NaN)
    gap = Yte - pred
    gap_mean = np.nanmean(gap, axis=1)
    # 부트스트랩: 변화 없음 아래 gap* (월 블록)
    nt, nf = len(train_m), len(test_m)
    sims = np.empty((B, nf))
    for bi in range(B):
        draw = rng.integers(0, nt, nt)
        Rd = R[draw]  # 학습월 블록 재표집
        dpred = np.full((nf, S), np.nan)
        for j, (ok, P) in enumerate(pinvs):
            rj = Rd[ok, j]
            rj = np.where(np.isnan(rj), 0.0, rj)  # 뽑힌 달에 그 계열 잔차가 없으면 0 (계열 평균 잔차 ≈ 0)
            dpred[:, j] = Xte @ (P @ rj)
        e = R[rng.integers(0, nt, nf)]  # 예측월 잔차 블록
        sims[bi] = np.nanmean(e - dpred, axis=1)
    lo_q, hi_q = np.nanpercentile(sims, [97.5, 2.5], axis=0)
    out = pd.DataFrame({"month": test_m.astype(str), "n_series": (~np.isnan(gap)).sum(axis=1), "gap_mean": gap_mean,
                        "ci95_lo": gap_mean - lo_q, "ci95_hi": gap_mean - hi_q})
    # 구간 평균: 같은 부트스트랩 반복에서 월 평균
    periods = {"2023-09..2023-12 (key)": ("2023-09", "2023-12"), "2023-01..2023-06": ("2023-01", "2023-06"),
               "2023-07..2023-08": ("2023-07", "2023-08"), "2024-01..2024-12": ("2024-01", "2024-12"),
               "2025-01..2025-12": ("2025-01", "2025-12")}
    prow = {}
    for k, (s0, s1) in periods.items():
        sel = (test_m >= pd.Period(s0)) & (test_m <= pd.Period(s1))
        g = float(gap_mean[sel].mean())
        sm_ = sims[:, sel].mean(axis=1)
        prow[k] = {"gap_mean": g, "ci95_lo": g - float(np.percentile(sm_, 97.5)), "ci95_hi": g - float(np.percentile(sm_, 2.5)),
                   "n_months": int(sel.sum())}
    insample_rmse = float(np.sqrt(np.nanmean(R ** 2)))
    return out, {"periods": prow, "train_resid_rmse": insample_rmse}


def main() -> None:
    rng = np.random.default_rng(rv.SEED)
    m = monthly()
    tabs, prows = [], []
    for y, lab in [("logp", "log unit price (monthly mean of daily log price)"), ("logq", "log landed volume (monthly total kg)")]:
        t, info = gap_analysis(m, y, rng)
        tabs.append(t.assign(outcome=lab))
        for k, v in info["periods"].items():
            prows.append({"outcome": lab, "period": k, **v, "train_resid_rmse_series_month": info["train_resid_rmse"]})
    T = pd.concat(tabs, ignore_index=True)
    P = pd.DataFrame(prows)
    f1 = rv.save(T, "R3a_monthly_gap")
    f2 = rv.save(P, "R3b_gap_periods")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for ax, (lab, g) in zip(axes, T.groupby("outcome", sort=False)):
        xm = pd.PeriodIndex(g.month, freq="M").to_timestamp()
        ax.fill_between(xm, g.ci95_lo, g.ci95_hi, color="0.8", label="95% CI (monthly block bootstrap)")
        ax.plot(xm, g.gap_mean, color="black", lw=1.5, marker="o", ms=3, label="Mean gap, 116 series")
        ax.axhline(0, color="0.4", lw=0.8)
        for d, ls in [("2023-07-01", "--"), ("2023-08-01", ":")]:
            ax.axvline(pd.Timestamp(d), color="0.3", ls=ls, lw=1)
        ax.set_ylabel("Actual − predicted (log)")
        ax.set_title(lab, fontsize=10)
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    axes[1].set_xlabel("Month (vertical lines: 2023-07 dashed, 2023-08 dotted)")
    fig.suptitle("Post hoc: monthly gap from 2019–2022 series×month FE + series trend model", fontsize=10)
    fig.tight_layout()
    rv.OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(rv.OUT / "R3_level_gap.png", dpi=200)
    pd.set_option("display.width", 220)
    print(P.to_string(index=False))
    print("saved:", f1, f2, "R3_level_gap.png")


if __name__ == "__main__":
    main()
