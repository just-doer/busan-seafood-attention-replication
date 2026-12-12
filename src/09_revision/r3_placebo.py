"""R3 위약(placebo) 검정 (사후 탐색 분석).

R3과 같은 모형(계열×달 고정효과 + 계열별 선형추세, 계열별 OLS, 116개 계열 월별 값)을 쓴다.
위약: 발견 기간 2020, 2021, 2022년을 하나씩 빼고 나머지 발견 연도(2019–2022 중 3개 연도)로 추정해 뺀 해를 예측한다.
뺀 해의 7–8월 평균 gap과 9–12월 평균 gap(116개 계열 평균의 월 평균)을 구한다.
비교: 2023년 값 두 가지
  (i)  R3 본 분석 (2019–2022 4개 연도로 추정, 2023 예측): 결과 파일 R3b_gap_periods.csv와 같은 값
  (ii) 학습 길이를 위약과 맞춘 값 (2020–2022 3개 연도로 추정, 2023 예측)
2023년 값이 위약 값들의 범위 밖인지, 위약 값 SD의 몇 배인지 표로 보인다. 위약 값이 3개뿐이라 경험적 p값은
1/4 단위로만 정해진다 (가장 극단이면 양측 p = 1/4 이상으로 해석할 수 없음 → 'p ≥ 0.25' 로 적는다).
같은 계산을 log 위판물량에도 한다. 2023년 7–8월 더미 회귀는 쓰지 않는다.
산출: results/revision/R3c_placebo_years.csv, R3d_placebo_compare.csv
실행: python -m src.09_revision.r3_placebo
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

rv = importlib.import_module("src.09_revision.common")
r3 = importlib.import_module("src.09_revision.r3_level_gap")


def year_gaps(m: pd.DataFrame, y: str, train_years: list[int], test_year: int) -> dict:
    train_m = pd.PeriodIndex([p for yr in train_years for p in pd.period_range(f"{yr}-01", f"{yr}-12", freq="M")])
    test_m = pd.period_range(f"{test_year}-01", f"{test_year}-12", freq="M")
    t0 = pd.Period("2019-01", freq="M")
    Y = m.pivot(index="ym", columns="series", values=y)
    Ytr, Yte = Y.reindex(train_m).to_numpy(), Y.reindex(test_m).to_numpy()
    Xtr, Xte = r3.design(train_m, t0), r3.design(test_m, t0)
    gap = np.full_like(Yte, np.nan)
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Ytr[:, j])
        b = np.linalg.pinv(Xtr[ok]) @ Ytr[ok, j]
        gap[:, j] = Yte[:, j] - Xte @ b
    g = np.nanmean(gap, axis=1)
    mo = np.array([p.month for p in test_m])
    return {"jul_aug": float(g[(mo >= 7) & (mo <= 8)].mean()), "sep_dec": float(g[mo >= 9].mean()),
            "jan_jun": float(g[mo <= 6].mean()), "n_series": int((~np.isnan(gap)).any(axis=0).sum())}


def main() -> None:
    m = r3.monthly()
    disc = [2019, 2020, 2021, 2022]
    rows = []
    for y, lab in [("logp", "log unit price"), ("logq", "log landed volume")]:
        for hold in [2020, 2021, 2022]:
            tr = [d for d in disc if d != hold]
            rows.append({"outcome": lab, "role": "placebo", "held_out_year": hold, "train_years": ",".join(map(str, tr)),
                         **year_gaps(m, y, tr, hold)})
        rows.append({"outcome": lab, "role": "2023 (main R3, 4 training years)", "held_out_year": 2023,
                     "train_years": "2019,2020,2021,2022", **year_gaps(m, y, disc, 2023)})
        rows.append({"outcome": lab, "role": "2023 (3 training years, matched)", "held_out_year": 2023,
                     "train_years": "2020,2021,2022", **year_gaps(m, y, [2020, 2021, 2022], 2023)})
    P = pd.DataFrame(rows)
    rv.save(P, "R3c_placebo_years")

    cmp_rows = []
    for lab, g in P.groupby("outcome", sort=False):
        pl = g[g.role == "placebo"]
        for role in ["2023 (main R3, 4 training years)", "2023 (3 training years, matched)"]:
            r = g[g.role == role].iloc[0]
            for per in ["jul_aug", "sep_dec"]:
                v, pv = r[per], pl[per].to_numpy()
                n_as_extreme = int((np.abs(pv) >= abs(v)).sum())
                cmp_rows.append({"outcome": lab, "period": per, "value_2023": v, "version_2023": role,
                                 "placebo_2020": pv[0], "placebo_2021": pv[1], "placebo_2022": pv[2],
                                 "placebo_mean": pv.mean(), "placebo_sd": pv.std(ddof=1),
                                 "z_vs_placebo": (v - pv.mean()) / pv.std(ddof=1),
                                 "abs_2023_over_max_abs_placebo": abs(v) / np.abs(pv).max(),
                                 "n_placebo_as_or_more_extreme": n_as_extreme,
                                 "empirical_p_two_sided": (n_as_extreme + 1) / (len(pv) + 1)})
    C = pd.DataFrame(cmp_rows)
    rv.save(C, "R3d_placebo_compare")
    pd.set_option("display.width", 250)
    print(P.to_string(index=False))
    print(C.to_string(index=False))


if __name__ == "__main__":
    main()
