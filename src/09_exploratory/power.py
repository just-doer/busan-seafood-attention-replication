"""09_exploratory ④ 기업 쪽 최소 검출 효과(MDE) (TASK_09). 탐색적 분석: 판정표 H1–H6은 바꾸지 않는다.

확인 단계 기업 표본(11개사, 사건 E2 2023-07-04·E3 2023-08-24)에서 실제로 쓴 검정의 표준오차로,
양측 유의수준 α에서 검정력 80%로 잡아낼 수 있는 최소 효과: MDE = (q_{1−α/2} + q_{0.80}) × SE.
  - 사건 CAR (H2a·H5a): 포트폴리오 SE = σ_p × √L (T25, Brown–Warner, t 자유도 = 추정창 일수 − 1).
    α = 0.05 (H5, 개별 검정)와 0.05/4 (H2 Holm(4)의 첫 단계, 가장 엄격). 두 사건 평균 CAR의 MDE도 (사건 간 독립 가정).
    보조: 기업 CAR 횡단면 SE = SD(기업 CAR)/√11, 자유도 10 (T26).
  - 일별 AR 패널 계수 (정규분포, 날짜 군집 SE, 06 firm과 같음): 관심 주효과 b (T28 full), 관심×연근해양식 비중 d (T29),
    관심×브리핑일 g (T30, 정례 S), 관심×표준화 로그 자산 (T31). α = 0.05와 Holm(6) 첫 단계 0.05/6 (H6 주 변수는 0.05만).
  - 사후(ex post) MDE다: 확인 표본에서 실제로 얻은 SE를 쓴다. 관측 계수와 나란히 둔다.
  - 해석 척도: 확인 표본 일별 AR의 SD(2021–2022 시장모형, 06 firm_panel)와 비교한 비율.

산출: config paths.exploratory_out / T52_firm_mde.csv. 실행: python -m src.09_exploratory.power
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from scipy import stats

ec = importlib.import_module("src.09_exploratory.common")
c = ec.c
POWER = 0.80


def mde_t(se: float, alpha: float, df: int) -> float:
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(POWER, df)) * se)


def mde_z(se: float, alpha: float) -> float:
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(POWER)) * se)


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(c.OUT / f"{name}.csv")


def main() -> None:
    pd.set_option("display.width", 220)
    _, ar = c.firm_panel(c.firm_returns())
    ar_sd = float(ar.ar.std())
    rows = []

    # 사건 CAR
    t25 = rd("T25_event_study_portfolio_CAR")
    t26 = rd("T26_event_study_firm_CAR")
    for r in t25.itertuples():
        w0, w1 = (int(v) for v in r.window.strip("[]").split(","))
        L = w1 - w0 + 1
        se = r.sigma_p_daily * np.sqrt(L)
        fc = t26[(t26.event == r.event) & (t26.window == r.window)].car
        se_cs = float(fc.std(ddof=1) / np.sqrt(len(fc)))
        for alpha, rule in [(0.05, "alpha 0.05 (H5 per test)"), (0.05 / 4, "alpha 0.05/4 (H2 Holm(4) first step)")]:
            rows.append({"family": "event_CAR_portfolio", "test_ref": "H2a/H5a (T25)", "item": f"{r.event} {r.window}",
                         "alpha": alpha, "alpha_rule": rule, "se": se, "df": int(r.df), "mde_80": mde_t(se, alpha, int(r.df)),
                         "observed": r.car_portfolio, "n_firms": int(r.n_firms)})
        rows.append({"family": "event_CAR_cross_section(aux)", "test_ref": "T26", "item": f"{r.event} {r.window}",
                     "alpha": 0.05, "alpha_rule": "alpha 0.05", "se": se_cs, "df": len(fc) - 1,
                     "mde_80": mde_t(se_cs, 0.05, len(fc) - 1), "observed": float(fc.mean()), "n_firms": len(fc)})
    # 두 사건 평균
    for wdw in t25.window.unique():
        g = t25[t25.window == wdw]
        w0, w1 = (int(v) for v in wdw.strip("[]").split(","))
        L = w1 - w0 + 1
        se = float(np.sqrt((g.sigma_p_daily ** 2 * L).sum()) / len(g))
        df = int(g.df.min())
        rows.append({"family": "event_CAR_portfolio_avg_2_events", "test_ref": "T25 (independence across events)",
                     "item": f"mean of 2 events {wdw}", "alpha": 0.05, "alpha_rule": "alpha 0.05", "se": se, "df": df,
                     "mde_80": mde_t(se, 0.05, df), "observed": float(g.car_portfolio.mean()), "n_firms": int(g.n_firms.iloc[0])})

    # 일별 AR 패널 계수
    t28 = rd("T28_firm_attention_main").query("sample == 'full'")
    t29 = rd("T29_firm_attention_x_share").query("share == 'sh_coastal'")
    t30 = rd("T30_H3_firm_trust_interaction")
    t30 = t30[t30.signal.str.startswith("S ")]
    t31 = rd("T31_H6_attention_x_logassets")
    specs = [("main_effect_b", "H2b (T28 full)", t28, "b", "se", "per 1 SD attention"),
             ("attention_x_coastal_share_d", "H2c (T29 sh_coastal)", t29, "d_interaction", "se_interaction",
              "AR response gap between 100% and 0% coastal/aquaculture share, per 1 SD attention"),
             ("attention_x_briefing_day_g", "H3 firm (T30 S)", t30, "g_z_x_S", "se_g", "AR response gap, briefing day vs other days, per 1 SD attention"),
             ("attention_x_logassets", "H6 (T31)", t31, "d_z_x_logassets", "se", "AR response change per 1 SD of log assets, per 1 SD attention")]
    for fam, ref, t, bcol, secol, unit in specs:
        for r in t.itertuples():
            alphas = [(0.05, "alpha 0.05")]
            if fam != "attention_x_logassets" or r.attention != "abn_news_cum7":
                alphas.append((0.05 / 6, "alpha 0.05/6 (Holm(6) first step)"))
            for alpha, rule in alphas:
                se = float(getattr(r, secol))
                rows.append({"family": fam, "test_ref": ref, "item": r.attention, "alpha": alpha, "alpha_rule": rule, "se": se,
                             "df": np.nan, "mde_80": mde_z(se, alpha), "observed": float(getattr(r, bcol)), "n_firms": 11,
                             "unit": unit, "primary_H6": bool(getattr(r, "primary_H6", False))})
    t = pd.DataFrame(rows)
    t["mde_over_daily_AR_sd"] = t.mde_80 / ar_sd
    t["daily_AR_sd_confirm"] = ar_sd
    t["power"] = POWER
    ec.save(t, "T52_firm_mde")
    print(f"확인 표본 일별 AR SD {ar_sd:.5f}")
    print(t[["family", "item", "alpha_rule", "se", "mde_80", "observed", "mde_over_daily_AR_sd"]].to_string(index=False))


if __name__ == "__main__":
    main()
