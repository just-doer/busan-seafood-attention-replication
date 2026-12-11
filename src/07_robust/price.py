"""07_robust 가격 경로 강건성 (TASK_07 ①–⑥a, ⑧ 가격). 모두 보조 분석: 사전등록 판정을 바꾸지 않는다. 확인 표본 2023–2025.

기준 모형은 06 H1(전체 행)·H4(사건 창 ±7일 밖 행): dlogp ~ 관심 시차 + vol_shock + 월·요일 더미 + 계열 FE, 계열·날짜 이중 군집.
보고 통계는 관심 계열별 누적 효과(시차 계수 합)와 양측 p, TOST(±0.005) p, 90% 구간, 최소 동등성 경계.
  ① T40 윈저라이즈: dlogp를 확인 표본 가격 행 전체의 1%·99% 분위수로 자른다.
  ② T41 주간 집계: 어종×어종상태 주간 전국 단가(주간 지역 패널의 두 지역 합), 연속 주 차분.
       관심 = 주(월–일) 합 / (일 SD×√7), 이번 주·지난주. 누적 = 두 계수 합. 사건 창과 겹치는 주는 H4에서 뺀다.
       2022-12-26 주의 확인 표본 부분(2023-01-01 하루)은 뺀다.
  ③ T42 부산 비교: 주간 지역 패널(부산권 = 산지조합 374·355 위판장, 그 외 = 나머지 전국), main_set=Y이고 확인 표본에서
       두 지역 모두 거래가 있는 어종×어종상태. 개체 = 어종×어종상태×지역. 관심(이번 주·지난주) + 부산×관심.
       부산 − 그 외 차이 = 부산×관심 계수 합. 지역별 누적 효과도 따로 보고.
  ④ T43 합산 패널: 어종상태를 합친 일별 패널(panel_species_daily_pooled), main_set=Y 어종상태가 1개 이상인 어종.
  ⑤ T44 n_news: 뉴스 관심을 전체 기사 수 n_news로 다시 만든 비정상 관심(03과 같은 AR(7)·발견 표본 고정 계수)으로 바꾼다.
  ⑥a T45 위약(냉동): 어종상태 냉동(30) 계열 중 2019–2022 거래 없는 날 비율 ≤ config robust.frozen_max_missing.
       수입 여부는 자료에 없어 구분하지 않는다 (open_issues #23).
  ⑧ T48(가격 부분) H3를 일일 브리핑 기간(첫 브리핑 ~ 주간 전환 전날)과 주간 기간(전환일 ~)으로 나눠 따로 추정.

산출: output/robust/T40–T45, T48_H3_by_briefing_regime_price. 실행: python -m src.07_robust.price
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

rc = importlib.import_module("src.07_robust.common")
c = rc.c
p06 = importlib.import_module("src.06_confirm.price")
LAG = {"abn_search": rc.lag_cols("abn_search"), "abn_news": rc.lag_cols("abn_news")}
WLAG = {v: [f"{v}_w0", f"{v}_w1"] for v in c.ATT}


def week_window_mask(ws: pd.Series) -> np.ndarray:
    m = np.zeros(len(ws), dtype=bool)
    for e in c.EVENTS:
        m |= ((ws <= e + pd.Timedelta(days=c.WIN)) & (ws + pd.Timedelta(days=6) >= e - pd.Timedelta(days=c.WIN))).to_numpy()
    return m


def daily_base() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    a, sd = c.attention_both()
    af, acols = c.attention_features(a, sd)
    x = rc.merge_att(c.price_frame(), af, rc.LAGS)
    return x, af, sd


def weekly_region() -> pd.DataFrame:
    w = rc.load_confirm("panel_species_weekly_region",
                        columns=["week_start", "species_code", "state_code", "is_busan_region", "main_set", "kg", "sales", "price_kg"])
    return w[w.week_start >= pd.Timestamp("2023-01-02")].copy()


def main() -> None:
    pd.set_option("display.width", 220)
    x, af, sd = daily_base()
    wm = c.in_event_window(x.date)
    print(f"[기준] 가격 행 {len(x):,}, 계열 {x.series.nunique()}, 사건 창 안 {wm.sum():,}")
    base = rc.h1_h4(x, "0_baseline(06 재계산)", LAG, wm)

    # ① 윈저라이즈
    lo, hi = x.dlogp.quantile(rc.R["winsor"])
    xw = x.assign(dlogp=x.dlogp.clip(lo, hi))
    n_clip = int(((x.dlogp < lo) | (x.dlogp > hi)).sum())
    t40 = rc.h1_h4(xw, "1_winsor_1_99", LAG, wm, {"winsor_lo": lo, "winsor_hi": hi, "n_clipped": n_clip})
    rc.save(pd.DataFrame(base + t40), "T40_winsor_H1_H4")
    print(f"① 윈저라이즈 [{lo:.4f}, {hi:.4f}], 잘린 행 {n_clip:,}")

    # ② 주간 집계 (전국)
    a, sd = c.attention_both()
    wa = rc.weekly_attention(a, sd)
    wcols = [col for v in WLAG.values() for col in v]
    wr = weekly_region()
    nat = (wr[wr.main_set == "Y"].groupby(["week_start", "species_code", "state_code"], as_index=False)[["kg", "sales"]].sum())
    nat["price_kg"] = nat.sales / nat.kg
    nat["key"] = nat.species_code.astype(str) + "_" + nat.state_code.astype(str)
    xn = rc.diff_frame(nat, "key", tcol="week_start", max_gap=7)
    xn = rc.merge_att(xn, wa.rename(columns={"week_start": "date"}), wcols, drop_partial=True)
    t41 = rc.h1_h4(xn, "2_weekly_national", WLAG, week_window_mask(xn.date))
    rc.save(pd.DataFrame(t41), "T41_weekly_H1_H4")
    print(f"② 주간: 행 {len(xn):,}, 계열 {xn.series.nunique()}, 주 {xn.date.nunique()}")

    # ③ 부산 대 그 외 (주간 지역 패널)
    r = wr[wr.main_set == "Y"].copy()
    r["sk"] = r.species_code.astype(str) + "_" + r.state_code.astype(str)
    both = r.groupby("sk").is_busan_region.nunique()
    r = r[r.sk.isin(both[both == 2].index)]
    r["key"] = r.sk + "_" + r.is_busan_region
    xr = rc.diff_frame(r, "key", tcol="week_start", max_gap=7)
    xr = rc.merge_att(xr, wa.rename(columns={"week_start": "date"}), wcols, drop_partial=True)
    xr["B"] = (xr.is_busan_region == "Y").astype(float)
    inter = []
    for col in wcols:
        xr[f"{col}_xB"] = xr[col] * xr.B
        inter.append(f"{col}_xB")
    rows = []
    for test, xx in [("H1", xr), ("H4", xr[~week_window_mask(xr.date)].reset_index(drop=True))]:
        res = c.panel_fe(xx, "dlogp", wcols + inter)
        dfree = c.n_clusters(xx) - 1
        meta = {"n_obs": int(res.nobs), "n_series": int(xx.series.nunique()), "n_species_state": int(xx.sk.nunique()),
                "n_busan_rows": int(xx.B.sum()), "n_dates": int(xx.date.nunique())}
        for v, names in WLAG.items():
            rows.append({"check": "3_busan_vs_other_weekly", "test": test, "attention": v, "stat": "other_regions_sum",
                         **rc.cum_test(res, names, dfree), **meta})
            rows.append({"check": "3_busan_vs_other_weekly", "test": test, "attention": v, "stat": "busan_minus_other_sum",
                         **rc.cum_test(res, [f"{n}_xB" for n in names], dfree), **meta})
            rows.append({"check": "3_busan_vs_other_weekly", "test": test, "attention": v, "stat": "busan_sum",
                         **rc.cum_test(res, names + [f"{n}_xB" for n in names], dfree), **meta})
    rc.save(pd.DataFrame(rows), "T42_busan_vs_other_weekly")
    print(f"③ 부산 비교: 어종×상태 {xr.sk.nunique()}, 개체 {xr.series.nunique()}, 행 {len(xr):,}")

    # ④ 합산 패널
    pp = rc.load_confirm("panel_species_daily_pooled", columns=["date", "species_code", "n_main_set_states", "kg", "price_kg"])
    pp = pp[pp.n_main_set_states >= 1].copy()
    xp = rc.merge_att(rc.diff_frame(pp, "species_code"), af, rc.LAGS)
    t43 = rc.h1_h4(xp, "4_pooled_states", LAG, c.in_event_window(xp.date))
    rc.save(pd.DataFrame(t43), "T43_pooled_H1_H4")
    print(f"④ 합산: 어종 {xp.series.nunique()}, 행 {len(xp):,}")

    # ⑤ n_news
    an, sdn = rc.attention_nnews_all()
    afn, _ = c.attention_features(an, sdn)
    xnn = rc.merge_att(c.price_frame(), afn, rc.LAGS)
    t44 = rc.h1_h4(xnn, "5_news_n_news_all", LAG, c.in_event_window(xnn.date),
                   {"sd_disc_abn_news_all": float(sdn["abn_news"])})
    rc.save(pd.DataFrame(t44), "T44_nnews_all_price")
    print(f"⑤ n_news: 발견 SD {sdn['abn_news']:.3f}")

    # ⑥a 위약: 냉동
    st, mx = rc.R["frozen_state_code"], rc.R["frozen_max_missing"]
    xf = rc.species_daily(lambda p: (p.state_code.astype(str) == st) & (p.miss_rate_disc <= mx))
    xf = rc.merge_att(xf, af, rc.LAGS)
    t45 = rc.h1_h4(xf, "6a_placebo_frozen", LAG, c.in_event_window(xf.date),
                   {"series_list": ";".join(sorted(xf.series.unique()))})
    rc.save(pd.DataFrame(t45), "T45_placebo_frozen")
    print(f"⑥a 냉동: 계열 {xf.series.nunique()} ({', '.join(sorted(xf.series.unique()))}), 행 {len(xf):,}")

    # ⑧ H3 가격: 일일 / 주간 기간
    xb, _ = p06.build()
    sw = c.weekly_switch_date()
    t = pd.read_csv(c.ROOT / "inputs" / "trust_signals.csv")
    first = pd.Timestamp(t[t.release_type == "regular_briefing"].date.dropna().min())
    rows = []
    for name, m in [(f"daily_briefing_period({first.date()}~{(sw - pd.Timedelta(days=1)).date()})", (xb.date >= first) & (xb.date < sw)),
                    (f"weekly_briefing_period({sw.date()}~)", xb.date >= sw)]:
        rr = pd.DataFrame(_h3(xb[m].reset_index(drop=True), name))
        rr["inter_p_holm"] = c.holm(rr.inter_p.tolist())
        rows.append(rr)
    t48 = pd.concat(rows, ignore_index=True)
    rc.save(t48, "T48_H3_by_briefing_regime_price")

    out = pd.DataFrame(base + t40 + t41 + t43 + t44 + t45)
    print(out[["check", "test", "attention", "coef", "se", "p_two_sided", "p_tost", "min_equiv_bound", "n_obs"]].to_string(index=False))
    print(pd.read_csv(rc.OUT / "T42_busan_vs_other_weekly.csv")[["test", "attention", "stat", "coef", "se", "p_two_sided", "n_obs"]].to_string(index=False))
    print(t48[["model", "attention", "inter_sum", "inter_se", "inter_p", "inter_p_holm", "base_sum_S0", "n_signal_dates", "dropped_collinear"]].to_string(index=False))


def _h3(xx: pd.DataFrame, label: str) -> list[dict]:
    """06 price의 H3 모형과 같은 식 (S + S×관심 시차 16개)."""
    from scipy import stats
    xx = xx.copy()
    inter = []
    for col in rc.LAGS:
        xx[f"{col}_xS"] = xx[col] * xx.S
        inter.append(f"{col}_xS")
    r = c.panel_fe(xx, "dlogp", rc.LAGS + ["S"] + inter)
    dfree = c.n_clusters(xx) - 1
    rows = []
    for v in c.ATT:
        bi, sei = c.lincomb(r, [f"{k}_xS" for k in rc.lag_cols(v)])
        b0, se0 = c.lincomb(r, rc.lag_cols(v))
        rows.append({"model": label, "attention": v, "inter_sum": bi, "inter_se": sei,
                     "inter_p": float(2 * stats.t.sf(abs(bi / sei), dfree)), "base_sum_S0": b0, "base_se_S0": se0,
                     "base_p_S0": float(2 * stats.t.sf(abs(b0 / se0), dfree)),
                     "dropped_collinear": ";".join(r.dropped_collinear), "n_obs": int(r.nobs),
                     "n_signal_dates": int(xx.loc[xx.S == 1, "date"].nunique()), "n_dates": int(xx.date.nunique())})
    return rows


if __name__ == "__main__":
    main()
