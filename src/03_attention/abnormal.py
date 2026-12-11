"""03_attention: 비정상 관심 (abnormal attention) — 요일 효과를 넣은 AR(7) 잔차.

모형 (계열마다 따로, 2026-12-10 연구자 지시 TASK_04):
    y_t = c + Σ_{k=1..7} φ_k y_{t−k} + Σ_{d=화..일} δ_d 1[요일_t = d] + e_t      (월요일 기준)
  - 추정: 2019–2022 (발견 표본)만, OLS. 첫 7일(2019-01-01~07)은 시차가 없어 빠진다.
  - 적용: 추정한 계수를 고정해 전체 기간(2019–2025)에 적용, 잔차 = y_t − ŷ_t. 2023 이후 다시 추정하지 않는다.
    시차는 실제 관측값을 쓴다 (2023-01-01의 시차는 2022-12-25~31).
계열:
  - abn_news   : y = n_news_analysis (빅카인즈 주 지표, open_issues #19)
  - abn_search : y = 네이버 '처리수관심' 2019–2022 단독 정규화 척도 (search_main_disc).
      2023 이후에는 disc 값이 없어, search_main_full(2019–2025 정규화)을 disc 척도로 환산해 쓴다
      (2026-12-10 연구자 결정 '환산 후 적용'): 환산 비율 = 2019–2022의 Σ disc / Σ full.
      발견 구간 abn_search는 full 값을 쓰지 않는다. 환산 비율은 출력·저장하지 않는다 (2023 이후 최댓값 정보를 담음).
출력: data/final/attention_daily.parquet에 abn_news, abn_search 열을 붙여 다시 저장 (있으면 바꿈).
      계수표 data/interim/abnormal_attention_ar7_params.csv (2019–2022 추정 결과).
점검: 2019–2022만. 2023 이후는 행 수만.
실행 순서: news_daily → attention_daily → abnormal.  python -m src.03_attention.abnormal
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.common import load_config, path, split_date

P = 7
DOW = ["화", "수", "목", "금", "토", "일"]  # 월요일 기준


def design(y: pd.Series, dates: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame({f"lag{k}": y.shift(k) for k in range(1, P + 1)})
    dow = dates.dt.dayofweek
    for i, name in enumerate(DOW, start=1):
        X[f"dow_{name}"] = (dow == i).astype(float)
    return sm.add_constant(X, has_constant="add")


def fit_apply(y: pd.Series, dates: pd.Series, disc: pd.Series) -> tuple[pd.Series, pd.DataFrame, dict]:
    X = design(y, dates)
    ok = X.notna().all(axis=1) & y.notna()
    est = ok & disc
    res = sm.OLS(y[est], X[est]).fit()
    pred = X[ok] @ res.params
    resid = pd.Series(np.nan, index=y.index)
    resid[ok] = y[ok] - pred
    # 2019–2022 구간에서 고정 계수 적용 잔차 = OLS 잔차
    assert np.allclose(resid[est], res.resid)
    tab = pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues})
    info = {"n_est": int(res.nobs), "r2": float(res.rsquared), "start": dates[est].min().date(),
            "end": dates[est].max().date(), "sum_phi": float(res.params[[f"lag{k}" for k in range(1, P + 1)]].sum())}
    return resid, tab, info


def main() -> None:
    split = split_date()
    f = path("final") / "attention_daily.parquet"
    d = pd.read_parquet(f).drop(columns=["abn_news", "abn_search"], errors="ignore")
    d = d.sort_values("date").reset_index(drop=True)
    assert not d.date.duplicated().any() and d.date.diff().dropna().eq(pd.Timedelta(days=1)).all(), "달력일이 연속이 아님"
    disc = d.date < split
    main_count = load_config()["attention"]["bigkinds"]["main_count"]

    # 검색: disc 척도 계열 (2023 이후는 full을 disc 척도로 환산)
    both = disc & d.search_main_disc.notna() & d.search_main_full.notna()
    assert both.sum() == disc.sum(), "2019–2022에 disc·full 중 빈 날이 있음"
    scale = d.loc[both, "search_main_disc"].sum() / d.loc[both, "search_main_full"].sum()  # 출력하지 않음
    y_search = d.search_main_disc.where(disc, d.search_main_full * scale)
    assert y_search.notna().all()

    out, tabs = {}, []
    for col, y in [("abn_news", d[main_count].astype(float)), ("abn_search", y_search.astype(float))]:
        r, tab, info = fit_apply(y, d.date, disc)
        out[col] = (r, info)
        tabs.append(tab.assign(series=col, source=main_count if col == "abn_news" else "search_main_disc",
                               n_est=info["n_est"], r2=info["r2"]).rename_axis("term").reset_index())
        d[col] = r
    d.to_parquet(f, index=False)
    tab = pd.concat(tabs, ignore_index=True)[["series", "source", "term", "coef", "se", "t", "p", "n_est", "r2"]]
    tab.to_csv(path("interim") / "abnormal_attention_ar7_params.csv", index=False, encoding="utf-8-sig")

    print(f"attention_daily: 행 {len(d):,} (2019–2022 {int(disc.sum()):,} / 2023~ {int((~disc).sum()):,}), 열 추가 abn_news, abn_search")
    for col, (r, info) in out.items():
        rd = r[disc]
        print(f"\n[{col}] 추정 2019–2022 {info['start']} ~ {info['end']}, N = {info['n_est']}, R² = {info['r2']:.3f}, Σφ = {info['sum_phi']:.3f}")
        t = tab[tab.series == col].set_index("term")
        print("  " + ", ".join(f"{k} {t.loc[k, 'coef']:.3f} ({t.loc[k, 'se']:.3f})" for k in t.index))
        print(f"  [2019–2022] 잔차: 결측 {int(rd.isna().sum())} (첫 7일), 평균 {rd.mean():.2e}, 표준편차 {rd.std():.3f}, "
              f"최대 {rd.max():.2f} ({d.loc[rd.idxmax(), 'date'].date()})")
        print(f"  2023~: 행 {int((~disc).sum()):,} (잔차 있는 행 {int(r[~disc].notna().sum()):,})")


if __name__ == "__main__":
    main()
