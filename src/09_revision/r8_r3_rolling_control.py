"""리뷰 2차 사후(post hoc) 탐색 분석 14–15: R3 월별 수준 gap의 롤링 위약과 대조 설계. 사전등록 판정 H1–H6 불변.

공통 모형은 R3과 같다: 계열별 OLS, 달(1–12월) 고정효과 + 선형추세(2019-01 = 0), 월별 값 = 거래일 log 단가 평균 / log 월 물량 합.

14) 롤링 위약: 발견 연도 Y ∈ {2019, 2020, 2021, 2022}를 하나씩 빼고 나머지 3개 연도로 추정해 Y를 예측한다
    (2019는 뒤 연도로 추정한 역예측). Y 안의 모든 연속 2개월 창(1–2월 … 11–12월, 연도마다 11개, 모두 44개)에서
    116계열 평균 gap의 2개월 평균을 구해 위약 분포로 쓴다. 해를 넘는 창(12–1월)은 두 모형이 섞여 쓰지 않는다.
    2023년 7–8월 값: R3 본 분석(2019–2022 학습, −0.063)과 학습 길이를 맞춘 값(2020–2022 학습).
    경험적 양측 p = (#{|위약| ≥ |2023|} + 1) / (44 + 1). 같은 연도 안의 창은 서로 겹치고 같은 모형을 써 독립이 아니다.
15) 대조 설계: 주표본(main_set=Y)은 활(10) 53계열과 냉장/신선(20) 63계열뿐이라 냉동·건조 계열이 없다.
    대조군 = 주표본 밖 냉동(30)·건(40) 계열 가운데 2019–2022 거래 없는 날 비율 ≤ 0.50 (config robust.frozen_max_missing,
    07 냉동 위약과 같은 기준을 건(40)에도 적용) 이고 2019–2022 48개월 중 44개월 이상 월 값이 있는 계열.
    집단별(활, 냉장/신선, 활+냉장/신선, 냉동+건) 2023년 7–8월·9–12월 평균 gap과 차이(활+냉장/신선 − 냉동+건).
    95% CI: R3과 같은 월 블록 부트스트랩 1,000회 (seed 42). 한 반복에서 모든 계열에 같은 달 블록을 뽑아 차이의 분포를 만든다.
    냉동·건조 계열에는 수입산이 섞였을 수 있으나 자료에 원산지가 없어 구분 못 한다 (확인 불가).
산출: results/revision/R8a_rolling_placebo_windows.csv, R8b_rolling_placebo_p.csv, R8c_control_series.csv, R8d_control_gaps.csv
실행: python -m src.09_revision.r8_r3_rolling_control
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

rv = importlib.import_module("src.09_revision.common")
r3 = importlib.import_module("src.09_revision.r3_level_gap")
c = rv.c
B = 1000
T0 = pd.Period("2019-01", freq="M")
COLS = ["date", "species_code", "state_code", "main_set", "kg", "price_kg"]


def monthly_all() -> pd.DataFrame:
    p = pd.concat([c.load("panel_species_daily", columns=COLS), c.load_confirm("panel_species_daily", columns=COLS)],
                  ignore_index=True)
    p = p[p.price_kg.notna() & (p.price_kg > 0) & (p.kg > 0)].copy()
    p["series"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    disc = p[p.date < "2023-01-01"]
    miss = 1 - disc.groupby("series").date.nunique() / 1461
    p["ym"] = p.date.dt.to_period("M")
    m = p.groupby(["series", "ym"]).agg(logp=("price_kg", lambda s: np.log(s).mean()), kg=("kg", "sum"),
                                        main_set=("main_set", "first"), state=("state_code", "first")).reset_index()
    m["logq"] = np.log(m.kg)
    m["miss_2019_2022"] = m.series.map(miss)
    return m


def fit_predict(Y: pd.DataFrame, train_m, test_m) -> np.ndarray:
    Ytr, Yte = Y.reindex(train_m).to_numpy(), Y.reindex(test_m).to_numpy()
    Xtr, Xte = r3.design(train_m, T0), r3.design(test_m, T0)
    gap = np.full_like(Yte, np.nan)
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Ytr[:, j])
        gap[:, j] = Yte[:, j] - Xte @ (np.linalg.pinv(Xtr[ok]) @ Ytr[ok, j])
    return gap


def months(years) -> pd.PeriodIndex:
    return pd.PeriodIndex([p for y in years for p in pd.period_range(f"{y}-01", f"{y}-12", freq="M")])


def rolling(m116: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    disc = [2019, 2020, 2021, 2022]
    wins, ps = [], []
    for y, lab in [("logp", "log unit price"), ("logq", "log landed volume")]:
        Y = m116.pivot(index="ym", columns="series", values=y)
        pl = []
        for hold in disc:
            g = np.nanmean(fit_predict(Y, months([d for d in disc if d != hold]), months([hold])), axis=1)
            for k in range(11):
                v = float(g[k:k + 2].mean())
                pl.append(v)
                wins.append({"outcome": lab, "held_out_year": hold, "window": f"{hold}-{k + 1:02d}..{hold}-{k + 2:02d}", "mean_gap": v})
        pl = np.array(pl)
        for ver, tr in [("2023 Jul–Aug, R3 main (2019–2022 training)", disc), ("2023 Jul–Aug, 3 training years (2020–2022)", [2020, 2021, 2022])]:
            g = np.nanmean(fit_predict(Y, months(tr), months([2023])), axis=1)
            v = float(g[6:8].mean())
            k = int((np.abs(pl) >= abs(v)).sum())
            ps.append({"outcome": lab, "version_2023": ver, "value_2023": v, "n_placebo_windows": len(pl),
                       "n_abs_ge": k, "empirical_p_two_sided": (k + 1) / (len(pl) + 1),
                       "placebo_mean": pl.mean(), "placebo_sd": pl.std(ddof=1), "placebo_p2.5": np.percentile(pl, 2.5),
                       "placebo_p97.5": np.percentile(pl, 97.5), "placebo_min": pl.min(), "placebo_max": pl.max()})
    return pd.DataFrame(wins), pd.DataFrame(ps)


def control(m: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_m, test_m = months([2019, 2020, 2021, 2022]), months([2023, 2024, 2025])
    nmon = m[m.ym.isin(train_m)].groupby("series").ym.nunique()
    grp = {}
    for s, g in m.groupby("series"):
        st, ms, miss = g.state.iloc[0], g.main_set.iloc[0], g.miss_2019_2022.iloc[0]
        if ms == "Y" and st == "10":
            grp[s] = "live (main)"
        elif ms == "Y" and st == "20":
            grp[s] = "fresh/chilled (main)"
        elif ms != "Y" and st in ("30", "40") and miss <= rv.CFG["robust"]["frozen_max_missing"] and nmon.get(s, 0) >= 44:
            grp[s] = "frozen/dried (control)"
    series_tab = pd.DataFrame([{"series": s, "group": g, "miss_2019_2022": float(m.loc[m.series == s, "miss_2019_2022"].iloc[0]),
                                "n_train_months": int(nmon.get(s, 0))} for s, g in grp.items()])
    rows = []
    for y, lab in [("logp", "log unit price"), ("logq", "log landed volume")]:
        Y = m[m.series.isin(grp)].pivot(index="ym", columns="series", values=y)
        cols = Y.columns.tolist()
        G = np.array([grp[s] for s in cols])
        Ytr, Yte = Y.reindex(train_m).to_numpy(), Y.reindex(test_m).to_numpy()
        Xtr, Xte = r3.design(train_m, T0), r3.design(test_m, T0)
        fit, pred, P = np.full_like(Ytr, np.nan), np.full_like(Yte, np.nan), []
        for j in range(len(cols)):
            ok = ~np.isnan(Ytr[:, j]); Pj = np.linalg.pinv(Xtr[ok]); b = Pj @ Ytr[ok, j]
            fit[:, j], pred[:, j] = Xtr @ b, Xte @ b; P.append((ok, Pj))
        R, gap = Ytr - fit, Yte - pred
        sims = np.empty((B, len(test_m), len(cols)))
        for bi in range(B):
            Rd = R[rng.integers(0, len(train_m), len(train_m))]
            dp = np.empty((len(test_m), len(cols)))
            for j, (ok, Pj) in enumerate(P):
                rj = np.where(np.isnan(Rd[ok, j]), 0.0, Rd[ok, j]); dp[:, j] = Xte @ (Pj @ rj)
            sims[bi] = R[rng.integers(0, len(train_m), len(test_m))] - dp
        tm = np.array([str(p) for p in test_m])
        sets = {"live (main)": G == "live (main)", "fresh/chilled (main)": G == "fresh/chilled (main)",
                "live + fresh (main 116)": np.isin(G, ["live (main)", "fresh/chilled (main)"]), "frozen/dried (control)": G == "frozen/dried (control)"}
        for per, (a0, a1) in {"2023-07..08": ("2023-07", "2023-08"), "2023-09..12": ("2023-09", "2023-12")}.items():
            sel = (tm >= a0) & (tm <= a1)
            vals, nulls = {}, {}
            for k, msk in sets.items():
                vals[k] = float(np.nanmean(gap[sel][:, msk], axis=1).mean())
                nulls[k] = np.nanmean(sims[:, sel][:, :, msk], axis=2).mean(axis=1)
                rows.append({"outcome": lab, "period": per, "group": k, "n_series": int(msk.sum()), "gap": vals[k],
                             "ci95_lo": vals[k] - np.percentile(nulls[k], 97.5), "ci95_hi": vals[k] - np.percentile(nulls[k], 2.5)})
            d = vals["live + fresh (main 116)"] - vals["frozen/dried (control)"]
            dn = nulls["live + fresh (main 116)"] - nulls["frozen/dried (control)"]
            rows.append({"outcome": lab, "period": per, "group": "difference: live+fresh − frozen/dried", "n_series": int(len(cols)),
                         "gap": d, "ci95_lo": d - np.percentile(dn, 97.5), "ci95_hi": d - np.percentile(dn, 2.5)})
    return series_tab, pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(rv.SEED)
    m = monthly_all()
    m116 = m[m.main_set == "Y"]
    assert m116.series.nunique() == 116
    w, p = rolling(m116)
    rv.save(w, "R8a_rolling_placebo_windows"); rv.save(p, "R8b_rolling_placebo_p")
    st, g = control(m, rng)
    rv.save(st, "R8c_control_series"); rv.save(g, "R8d_control_gaps")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(p.to_string(index=False)); print(st.group.value_counts()); print(g.to_string(index=False))


if __name__ == "__main__":
    main()
