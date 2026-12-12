"""리뷰 2차 사실 확인용 계산 (사후(post hoc) 탐색 분석 아님: 기존 결과의 SE·CI 계산과 자료 기술). 판정 불변.

5) 사건 CAR 4개(06 firm.py와 같은 방법)의 SE = σ_p·√L, 95% CI = CAR ± t(0.975, df)·SE. r4_event_study.run()을 다시 돌린다
   (기존 추정창 규칙 → output 표 T25와 같은 값).
6) Naver 검색지수: 발견 파일(search_main_disc, 2019–2022 단독 정규화)과 전체 파일(search_main_full, 2019–2025 정규화)의 확인 구간 값 기술통계.
   03_attention/abnormal.py의 환산 배수 scale = Σdisc/Σfull (2019–2022 겹치는 날)은 저장되지 않았다. 확인 패널만으로 역산한다:
   abn_search_t = scale·full_t − Σ_k φ_k·scale·full_{t−k} − 상수 − 요일효과 (2023-01-08 이후, 시차가 모두 확인 구간)이므로
   abn_search를 full_t..full_{t−7}과 요일 더미에 회귀하면 full_t의 계수 = scale (R² ≈ 1이면 역산이 맞다).
   2019–2022 구간의 전체 파일 값은 공용 로더로 읽을 수 있는 파일에 없어(발견 패널에서 열을 뺐다) 그 값이 0·1인 날의 비율은 확인 불가.
   대신 2019–2022 전체 파일 평균 = Σdisc / scale / 일수 를 적는다.
9) 11개 기업 FY2021 특성: 노출 비중(panel_firm 열, 기업 안 상수), 총자산·로그 자산·부채비율·재무제표 구분(firm_chars_fy2021).
7) 소매: output/exploratory T53(계열 목록)·T54(추정)에서 품목별 계열 수, 집합 정의별 계열 수, 사건 창 밖 최소 동등 경계와 소매 SD 대비 %.
산출: results/revision/R6a_event_CAR_se_ci.csv, R6b_naver_index.csv, R6c_firm_chars.csv, R6d_retail_series.csv, R6e_retail_bounds.csv
실행: python -m src.09_revision.r6_facts
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from scipy import stats

from src.common import ROOT

rv = importlib.import_module("src.09_revision.common")
r4 = importlib.import_module("src.09_revision.r4_event_study")
c = rv.c
EXPL = ROOT / "output" / "exploratory"


def event_se() -> pd.DataFrame:
    port, _ = r4.run(c.firm_returns(), "relative [-250,-30]")
    port = port[port.event != "2023-08-22"].copy()  # 사전등록 사건 2개만
    L = port.window.map({"[-1,1]": 3, "[0,5]": 6})
    port["se"] = port.sigma_p_daily * np.sqrt(L)
    tq = stats.t.ppf(0.975, port.df)
    port["ci95_lo"], port["ci95_hi"] = port.car_portfolio - tq * port.se, port.car_portfolio + tq * port.se
    return port[["event", "event_label", "window", "car_portfolio", "se", "ci95_lo", "ci95_hi", "t", "p", "df", "sigma_p_daily"]]


def naver() -> pd.DataFrame:
    d = c.load("attention_daily", columns=["date", "search_main_disc"])
    f = c.load_confirm("attention_daily", columns=["date", "search_main_full", "abn_search"])
    # scale 역산
    g = f.sort_values("date").reset_index(drop=True)
    X = pd.concat([g.search_main_full.shift(k).rename(f"full_l{k}") for k in range(8)], axis=1)
    dow = pd.get_dummies(g.date.dt.dayofweek, prefix="dow", drop_first=True, dtype=float)
    Z = pd.concat([X, dow], axis=1)
    ok = (g.date >= "2023-01-08") & Z.notna().all(axis=1)
    A = np.column_stack([np.ones(ok.sum()), Z[ok].to_numpy()])
    b, *_ = np.linalg.lstsq(A, g.abn_search[ok].to_numpy(), rcond=None)
    fit = A @ b
    resid = g.abn_search[ok].to_numpy() - fit
    r2 = 1 - (resid ** 2).sum() / ((g.abn_search[ok] - g.abn_search[ok].mean()) ** 2).sum()
    scale = float(b[1])
    rows = []

    def desc(s: pd.Series, lab: str, dates: pd.Series) -> dict:
        s = s.dropna()
        return {"series": lab, "n_days": len(s), "mean": s.mean(), "sd": s.std(), "min": s.min(), "p25": s.quantile(.25),
                "median": s.median(), "p75": s.quantile(.75), "max": s.max(), "share_eq0": (s == 0).mean(),
                "share_le1": (s <= 1).mean(), "date_of_max": str(pd.to_datetime(dates)[s.idxmax()].date())}
    rows.append(desc(d.search_main_disc, "discovery file (2019–2022 own normalisation), 2019–2022", d.date))
    rows.append(desc(f.search_main_full, "full file (2019–2025 normalisation), 2023–2025 part", f.date))
    rows.append(desc(f.search_main_full * scale, "full file × recovered scale (discovery units), 2023–2025", f.date))
    out = pd.DataFrame(rows)
    out["recovered_scale"] = scale
    out["scale_recovery_r2"] = r2
    out["implied_full_mean_2019_2022"] = d.search_main_disc.sum() / scale / len(d)
    out["share_0_or_1_full_2019_2022"] = "확인 불가 (2019–2022 전체 파일 값이 공용 로더 범위 밖)"
    # 추정 환산값 (전체 파일 = 발견 파일 / scale 이 정확히 성립한다는 가정; 원 파일 값 자체는 확인 불가)
    out["implied_share_full_eq0_2019_2022"] = float((d.search_main_disc == 0).mean())
    out["implied_share_full_le1_2019_2022"] = float((d.search_main_disc / scale <= 1).mean())
    out["implied_share_full_lt0.5_2019_2022"] = float((d.search_main_disc / scale < 0.5).mean())
    return out


def firm_chars() -> pd.DataFrame:
    f = c.firm_returns()
    sh = f.groupby(["stock_code", "name"])[list(c.SHARES) + ["mkt_index", "is_holding"]].agg(
        lambda s: s.dropna().iloc[0] if s.dropna().nunique() == 1 else f"not constant ({s.nunique()})").reset_index()
    ch = c.load("firm_chars_fy2021", columns=["stock_code", "fs_div", "assets", "log_assets", "liabilities", "equity", "debt_ratio"])
    out = sh.merge(ch, on="stock_code", how="left", validate="one_to_one")
    out["assets_bn_krw"] = out.assets / 1e9
    return out


def retail() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(EXPL / "T53_retail_series.csv", dtype={"item_cd": str})
    cnt = (s.groupby(["sample", "item_cd", "item_nm"])
           .agg(n_series=("series", "nunique"), n_matched=("set_matched", "sum"), n_matched_fresh=("set_matched_fresh", "sum"))
           .reset_index())
    t = pd.read_csv(EXPL / "T54_retail_vs_auction.csv")
    t = t[(t["sample"] == "confirmation_2023_2025") & t.test.str.startswith("H4_type")]
    t = t[["market", "set", "controls", "attention", "coef", "se", "ci90_lo", "ci90_hi", "min_equiv_bound", "dep_sd",
           "bound_pct_of_dep_sd", "n_series", "n_obs", "df_t"]].copy()
    t["min_bound_pct_of_dep_sd"] = 100 * t.min_equiv_bound / t.dep_sd
    return cnt, t


def main() -> None:
    a = event_se(); rv.save(a, "R6a_event_CAR_se_ci")
    n = naver(); rv.save(n, "R6b_naver_index")
    fc = firm_chars(); rv.save(fc, "R6c_firm_chars")
    cnt, rb = retail(); rv.save(cnt, "R6d_retail_series"); rv.save(rb, "R6e_retail_bounds")
    pd.set_option("display.width", 260, "display.max_columns", 40)
    for t in (a, n, fc, cnt, rb):
        print(t.to_string(index=False)); print()


if __name__ == "__main__":
    main()
