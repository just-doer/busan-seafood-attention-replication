"""06_confirm 가격 경로: H1, H3(가격), H4. 정의는 logs/deviations.md "사전등록 보완(결과 확인 전)" §B·§D·§E.

H1: dlogp ~ Σ_{k=0..7} (abn_search_lk + abn_news_lk)/SD_disc + vol_shock + 월·요일 더미 + 계열 FE, 계열·날짜 이중 군집.
    판정 통계: 관심 계열별 누적 효과 Σ_k β_k (관심 1 SD가 8일에 걸쳐 로그 단가에 주는 합). 음(−)이고 Holm(2개) p < 0.05 → 지지.
    보조: 관심 계수 16개 결합 Wald 검정 (P1 초안).
H3(가격): H1 + S_t + S_t × 관심 시차 16개. S_t = 그날 수산물 방사능 검사 결과가 든 정례 브리핑 (inputs/trust_signals.csv).
    판정: 계열별 상호작용 합 > 0, Holm(2개) p < 0.05, 그리고 S=0일 때의 누적 효과가 음(−) → 지지.
    보조: ① 주간 전환 이후만 ② 일일 브리핑 기간 더미 R_t와 R_t × 관심 통제 ③ S_{t−1}
    ④ 별도 발표(adhoc 3건): 발표일~6일 뒤 7일 창 A_t, A_t × 7일 누적 관심(2개) 상호작용 (날짜가 3개뿐이라 시차 16개 상호작용은 식별 불가)
H4: 사건 창(2023-07-04, 2023-08-24 각 ±7일) 밖 행으로 H1 모형. 주 추정치 = 계열별 0–7일 시차 계수 합(누적 효과).
    TOST 경계 ±0.005, t 분포 자유도 = min(계열 수, 날짜 수) − 1. 보조: 90%·95% 구간, 최소 동등성 경계
    (= max(|90% 하한|, |90% 상한|), 이 자료로 TOST를 통과하는 가장 작은 대칭 경계), 시차별 TOST.
    판정: 두 계열 모두 p_TOST < 0.05 → 지지 / 한 계열이라도 90% 구간 전체가 경계 밖 → 기각(효과 있음)
          / 그 밖 → 지지 안 됨(정밀도 부족).

산출: output/confirm/T21–T24. 실행: python -m src.06_confirm.price
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from scipy import stats

c = importlib.import_module("src.06_confirm.common")
ALPHA = c.C["alpha"]
BOUND = c.C["tost_bound"]


def lag_cols(v: str) -> list[str]:
    return [f"{v}_l{k}" for k in range(c.L + 1)]


LAGS = lag_cols("abn_search") + lag_cols("abn_news")


def build() -> pd.DataFrame:
    a, sd = c.attention_both()
    af, _ = c.attention_features(a, sd)
    p = c.price_frame()
    x = p.merge(af, on="date", how="left", validate="many_to_one")
    assert x[LAGS + ["abn_search_cum7", "abn_news_cum7"]].notna().all().all()
    s = c.trust_days("regular")
    x = x.merge(s, on="date", how="left").fillna({"S": 0})
    s1 = s.assign(date=s.date + pd.Timedelta(days=1)).rename(columns={"S": "S_lag1"})
    x = x.merge(s1, on="date", how="left").fillna({"S_lag1": 0})
    x["A7"] = c.adhoc_window(x.date)
    return x, sd


def cum_rows(res, x, label: str, extra: dict | None = None) -> list[dict]:
    rows = []
    df = c.n_clusters(x) - 1
    for v in ("abn_search", "abn_news"):
        b, se = c.lincomb(res, lag_cols(v))
        t = b / se
        rows.append({"model": label, "attention": v, "stat": "sum_l0_l7", "coef": b, "se": se, "t": t,
                     "p_two_sided": float(2 * stats.t.sf(abs(t), df)), "n_obs": int(res.nobs),
                     "n_series": int(x.series.nunique()), "n_dates": int(x.date.nunique()), **(extra or {})})
    return rows


def adhoc_model(x: pd.DataFrame) -> list[dict]:
    xx = x.copy()
    cum = ["abn_search_cum7", "abn_news_cum7"]
    for v in cum:
        xx[f"{v}_xA"] = xx[v] * xx.A7
    r = c.panel_fe(xx, "dlogp", LAGS + ["A7"] + [f"{v}_xA" for v in cum])
    dfree = c.n_clusters(xx) - 1
    rows = []
    for v in cum:
        b, se = float(r.params[f"{v}_xA"]), float(r.std_errors[f"{v}_xA"])
        rows.append({"model": "H3_aux_adhoc_7day_window_x_cum7", "signal": "A7", "attention": v.replace("_cum7", ""),
                     "inter_sum": b, "inter_se": se, "inter_p": float(2 * stats.t.sf(abs(b / se), dfree)),
                     "S_coef": float(r.params.get("A7", np.nan)), "dropped_collinear": ";".join(r.dropped_collinear),
                     "n_obs": int(r.nobs), "n_signal_dates": int(xx.loc[xx.A7 == 1, "date"].nunique()),
                     "n_dates": int(xx.date.nunique())})
    return rows


def main() -> None:
    x, sd = build()
    out = c.out_dir()
    print(f"[가격] 확인 표본 행 {len(x):,}, 계열 {x.series.nunique()}, 날짜 {x.date.nunique()} "
          f"({x.date.min().date()} ~ {x.date.max().date()}); 관심 SD(발견) search {sd['abn_search']:.4f}, news {sd['abn_news']:.4f}")

    # ---------------- H1
    r1 = c.panel_fe(x, "dlogp", LAGS)
    coefs = pd.DataFrame({"term": r1.params.index, "coef": r1.params.values, "se": r1.std_errors.values,
                          "t": r1.tstats.values, "p": r1.pvalues.values})
    coefs = coefs[coefs.term.isin(LAGS + ["vol_shock"])]
    h1 = pd.DataFrame(cum_rows(r1, x, "H1"))
    h1["p_holm"] = c.holm(h1.p_two_sided.tolist())
    R = np.zeros((len(LAGS), len(r1.params)))
    for i, n in enumerate(LAGS):
        R[i, list(r1.params.index).index(n)] = 1
    w = r1.wald_test(restriction=R, value=np.zeros(len(LAGS)))
    h1_joint = {"model": "H1", "attention": "both", "stat": "joint_wald_16", "coef": np.nan, "se": np.nan,
                "t": float(w.stat), "p_two_sided": float(w.pval), "n_obs": int(r1.nobs), "p_holm": np.nan,
                "n_series": int(x.series.nunique()), "n_dates": int(x.date.nunique())}
    t21 = pd.concat([h1, pd.DataFrame([h1_joint]),
                     coefs.rename(columns={"term": "attention", "p": "p_two_sided"}).assign(model="H1", stat="coef")],
                    ignore_index=True)
    c.save(t21, "T21_H1_price_fe")
    print(r1.summary.tables[0])

    # ---------------- H3 (가격)
    def h3_model(xx: pd.DataFrame, sname: str, label: str, extra_regs: list[str] | None = None):
        xx = xx.copy()
        inter = []
        for col in LAGS:
            xx[f"{col}_xS"] = xx[col] * xx[sname]
            inter.append(f"{col}_xS")
        regs = LAGS + [sname] + inter + (extra_regs or [])
        r = c.panel_fe(xx, "dlogp", regs)
        rows = []
        dfree = c.n_clusters(xx) - 1
        for v in ("abn_search", "abn_news"):
            bi, sei = c.lincomb(r, [f"{k}_xS" for k in lag_cols(v)])
            b0, se0 = c.lincomb(r, lag_cols(v))
            rows.append({"model": label, "signal": sname, "attention": v, "inter_sum": bi, "inter_se": sei,
                         "inter_p": float(2 * stats.t.sf(abs(bi / sei), dfree)), "base_sum_S0": b0, "base_se_S0": se0,
                         "base_p_S0": float(2 * stats.t.sf(abs(b0 / se0), dfree)), "S_coef": float(r.params.get(sname, np.nan)),
                         "dropped_collinear": ";".join(r.dropped_collinear),
                         "n_obs": int(r.nobs), "n_signal_dates": int(xx.loc[xx[sname] == 1, "date"].nunique()),
                         "n_dates": int(xx.date.nunique())})
        return rows

    rows = h3_model(x, "S", "H3_main")
    main_rows = pd.DataFrame(rows)
    main_rows["inter_p_holm"] = c.holm(main_rows.inter_p.tolist())
    sw = c.weekly_switch_date()
    first = pd.Timestamp(pd.read_csv(c.ROOT / "inputs" / "trust_signals.csv").query("release_type == 'regular_briefing'").date.dropna().min())
    xr = x.copy()
    xr["R"] = ((xr.date >= first) & (xr.date < sw)).astype(float)
    rcols = []
    for col in LAGS:
        xr[f"{col}_xR"] = xr[col] * xr.R
        rcols.append(f"{col}_xR")
    aux = (h3_model(x[x.date >= sw], "S", f"H3_aux_weekly_only(>= {sw.date()})")
           + h3_model(xr, "S", "H3_aux_regime_controls", ["R"] + rcols)
           + h3_model(x, "S_lag1", "H3_aux_S_lag1")
           + adhoc_model(x))
    t23 = pd.concat([main_rows, pd.DataFrame(aux)], ignore_index=True)
    t23["regime_switch_date"] = str(sw.date())
    t23["first_briefing_date"] = str(first.date())
    c.save(t23, "T23_H3_price_trust_interaction")

    # ---------------- H4
    xo = x[~c.in_event_window(x.date)].reset_index(drop=True)
    r4 = c.panel_fe(xo, "dlogp", LAGS)
    dfree = c.n_clusters(xo) - 1
    rows = []
    for v in ("abn_search", "abn_news"):
        for stat_name, names in [("sum_l0_l7", lag_cols(v))] + [(f"lag{k}", [f"{v}_l{k}"]) for k in range(c.L + 1)]:
            b, se = c.lincomb(r4, names)
            p_lo = float(stats.t.sf((b + BOUND) / se, dfree))   # H0: b ≤ −bound
            p_hi = float(stats.t.cdf((b - BOUND) / se, dfree))  # H0: b ≥ +bound
            tq = stats.t.ppf(1 - ALPHA, dfree)
            tq2 = stats.t.ppf(1 - ALPHA / 2, dfree)
            lo, hi = b - tq * se, b + tq * se
            outside = (lo > BOUND) or (hi < -BOUND)  # 90% 구간 전체가 경계 밖 = |효과| > 경계 단측 5% 유의
            rows.append({"attention": v, "stat": stat_name, "coef": b, "se": se, "ci90_lo": lo, "ci90_hi": hi,
                         "ci95_lo": b - tq2 * se, "ci95_hi": b + tq2 * se,
                         "p_lower": p_lo, "p_upper": p_hi, "p_tost": max(p_lo, p_hi), "bound": BOUND,
                         "min_equiv_bound": max(abs(lo), abs(hi)),  # 이 자료로 TOST(5%)를 통과하는 가장 작은 대칭 경계
                         "equivalent_at_5pct": max(p_lo, p_hi) < ALPHA, "beyond_bound_at_5pct": outside,
                         "zero_outside_ci95": (b - tq2 * se > 0) or (b + tq2 * se < 0),
                         "verdict_component": "동등" if max(p_lo, p_hi) < ALPHA else ("경계 밖(효과 있음)" if outside else "정밀도 부족"),
                         "primary": stat_name == "sum_l0_l7",
                         "n_obs": int(r4.nobs), "n_series": int(xo.series.nunique()), "n_dates": int(xo.date.nunique()),
                         "df_t": dfree, "excluded_rows": int(len(x) - len(xo))})
    t22 = pd.DataFrame(rows)
    c.save(t22, "T22_H4_tost")

    # 요약 출력
    pd.set_option("display.width", 200)
    print("\n[H1] 누적 효과 (관심 1 SD, 0–7일 합)\n", t21[t21.stat.isin(["sum_l0_l7", "joint_wald_16"])]
          [["attention", "stat", "coef", "se", "p_two_sided", "p_holm", "n_obs"]].to_string(index=False))
    print("\n[H3 가격]\n", t23[["model", "attention", "inter_sum", "inter_se", "inter_p", "base_sum_S0", "n_signal_dates"]].to_string(index=False))
    print("\n[H4 TOST 주 통계]\n", t22[t22.primary][["attention", "coef", "se", "ci90_lo", "ci90_hi", "p_tost", "min_equiv_bound", "verdict_component", "n_obs", "excluded_rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
