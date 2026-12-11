"""09_exploratory ① 위판 물량 반응, ③ 동등성 경계 근거 (TASK_09). 탐색적 분석: 판정표 H1–H6은 바꾸지 않는다.

① T50: H1·H4와 같은 모형(관심 시차 0–7 검색·뉴스 16개, 월·요일 더미, 계열 FE, 계열·날짜 이중 군집)에서
   종속변수를 로그 위판 물량 변화 dlogkg(= 로그 kg − 직전 거래일 로그 kg, 간격 ≤ 7일)로 바꾼다.
   - 주 명세(물량): vol_shock 통제를 뺀다. vol_shock = 로그 kg − 계열 평균이라 당일 로그 kg가 종속변수와 양변에 같이 들어가기 때문.
   - 보조(물량): 가격 모형과 글자 그대로 같게 vol_shock을 넣은 것도 같이 보고한다.
   - 비교용으로 같은 표본의 가격(dlogp, 06과 같은 모형)도 나란히 둔다.
   확인 표본(2023–2025, 사건 E2·E3)과 발견 표본(2019–2022, 사건 E1 2021-04-13) 둘 다. H4형 = 사건 ±7일 밖 행.
   관심 척도는 발견 표본 SD (확인 표본 첫 7일 시차는 2022년 말 값, 발견 표본 첫 7일은 시차가 없어 빠짐).
   TOST 열은 가격 경계 ±0.005를 그대로 쓴 참고값이다 (물량에 대한 등록 경계는 없음).
③ T51: main_set 일별 로그 단가 변화(dlogp)의 표준편차 (전체, 계열 평균을 뺀 within, 계열별 SD 중앙값)와
   ±0.005가 그 SD의 몇 %인지. 발견·확인 표본 각각.

산출: config paths.exploratory_out / T50_volume_H1_H4.csv, T51_bound_rationale.csv. 실행: python -m src.09_exploratory.volume
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

ec = importlib.import_module("src.09_exploratory.common")
c, rc = ec.c, ec.rc
LAG = {v: rc.lag_cols(v) for v in c.ATT}
REGS = rc.LAGS


def frame(p: pd.DataFrame) -> pd.DataFrame:
    """06 price_frame과 같은 계산(main_set=Y, 계열별 직전 거래일 차분, 간격 ≤ 7일)에 로그 물량 차분 dlogkg를 더한다.
    차분은 간격 필터 전에 계산한다 (06과 같은 순서)."""
    p = p[p.main_set == "Y"].dropna(subset=["price_kg"]).copy()
    p = p.sort_values(["species_code", "state_code", "date"]).reset_index(drop=True)
    p["series"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
    p["logp"] = np.log(p.price_kg)
    p["logkg"] = np.log(p.kg)
    g = p.groupby("series")
    p["gap"] = g.date.diff().dt.days
    p["dlogp"] = p.logp - g.logp.shift(1)
    p["dlogkg"] = p.logkg - g.logkg.shift(1)
    p["vol_shock"] = p.logkg - g.logkg.transform("mean")
    p["month"] = p.date.dt.month
    p["dow"] = p.date.dt.dayofweek
    return p[p.gap.notna() & (p.gap <= c.D["max_gap_days"])].reset_index(drop=True)


COLS = ["date", "species_code", "state_code", "main_set", "kg", "price_kg"]


def samples():
    # 확인 표본
    a, sd = c.attention_both()
    af, _ = c.attention_features(a, sd)
    xc = frame(c.load_confirm("panel_species_daily", columns=COLS))
    ref = c.price_frame()
    assert len(xc) == len(ref) and np.allclose(xc.dlogp.to_numpy(), ref.dlogp.to_numpy()) \
        and np.allclose(xc.vol_shock.to_numpy(), ref.vol_shock.to_numpy()), "06 price_frame과 다름"
    xc = rc.merge_att(xc, af, REGS)
    # 발견 표본
    a0, sd0 = ec.discovery_attention()
    af0, _ = c.attention_features(a0, sd0)
    x0 = frame(c.load("panel_species_daily", columns=COLS)).merge(af0, on="date", how="left", validate="many_to_one")
    n0 = len(x0)
    x0 = x0.dropna(subset=REGS).reset_index(drop=True)
    print(f"[발견] 관심 시차가 없는 첫 날들 제외 {n0 - len(x0):,}행")
    return [("confirmation_2023_2025", xc, c.in_event_window(xc.date), "E2 2023-07-04, E3 2023-08-24"),
            ("discovery_2019_2022", x0, ec.discovery_event_window(x0.date), "E1 2021-04-13")]


def main() -> None:
    pd.set_option("display.width", 220)
    S = samples()
    rows = []
    for label, x, wm, events in S:
        for dep, ctrl, spec in [("dlogkg", (), "volume_main(no vol_shock)"),
                                ("dlogkg", ("vol_shock",), "volume_aux(with vol_shock)"),
                                ("dlogp", ("vol_shock",), "price(06 model)")]:
            xx_all = x.dropna(subset=[dep]).reset_index(drop=True)
            wmask = wm[x[dep].notna().to_numpy()]
            for test, xx in [("H1_type(all rows)", xx_all), ("H4_type(outside event windows)", xx_all[~wmask].reset_index(drop=True))]:
                res = ec.panel_fe(xx, dep, REGS, ctrl)
                dfree = c.n_clusters(xx) - 1
                for v, names in LAG.items():
                    rows.append({"sample": label, "events": events, "dependent": dep, "spec": spec, "test": test,
                                 "attention": v, "stat": "sum_l0_l7", **rc.cum_test(res, names, dfree),
                                 "n_obs": int(res.nobs), "n_series": int(xx.series.nunique()),
                                 "n_dates": int(xx.date.nunique()), "dep_mean": float(xx[dep].mean()),
                                 "dep_sd": float(xx[dep].std())})
                print(f"  {label} {spec} {test}: N {int(res.nobs):,}")
    t50 = pd.DataFrame(rows).rename(columns={"p_tost": "p_tost_ref_bound_0.005", "tost_component": "tost_ref_component",
                                             "min_equiv_bound": "min_equiv_bound"})
    t50["holm_p_within_model"] = np.nan
    for _, g in t50.groupby(["sample", "dependent", "spec", "test"]):
        t50.loc[g.index, "holm_p_within_model"] = c.holm(g.p_two_sided.tolist())
    ec.save(t50, "T50_volume_H1_H4")
    print(t50[["sample", "spec", "test", "attention", "coef", "se", "p_two_sided", "ci90_lo", "ci90_hi", "n_obs"]].to_string(index=False))

    # ③ 동등성 경계 근거
    rows = []
    for label, x, wm, _ in S:
        d = x.dlogp
        within = d - x.groupby("series").dlogp.transform("mean")
        per = x.groupby("series").dlogp.std()
        for name, sd, n in [("SD pooled (all series-days)", d.std(), len(d)),
                            ("SD within series (series mean removed)", within.std(), len(d)),
                            ("median of series SDs", per.median(), int(per.notna().sum())),
                            ("SD pooled, outside event windows", d[~wm].std(), int((~wm).sum()))]:
            rows.append({"sample": label, "measure": name, "value": float(sd), "n": int(n),
                         "bound": rc.BOUND, "bound_pct_of_measure": 100 * rc.BOUND / float(sd)})
        rows.append({"sample": label, "measure": "mean |dlogp|", "value": float(d.abs().mean()), "n": len(d),
                     "bound": rc.BOUND, "bound_pct_of_measure": 100 * rc.BOUND / float(d.abs().mean())})
    t51 = pd.DataFrame(rows)
    ec.save(t51, "T51_bound_rationale")
    print(t51.to_string(index=False))


if __name__ == "__main__":
    main()
