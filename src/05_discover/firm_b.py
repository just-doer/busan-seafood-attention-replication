"""05_discover 분석 B: 기업 — 시장모형 비정상수익률(AR)과 관심.

준비 (공용 로더):
  - 시장모형: 기업별 ret = α + β·mkt_ret 를 2019–2020으로 추정, 2021–2022 AR = ret − α̂ − β̂·mkt_ret (common.market_model)
  - 기업 특성: firm_chars_fy2021 (FY2021 자산총계·부채비율; 연결 7곳, 별도 4곳 open_issues #21)
특징: 관심 시차(0..7)·7일 누적 (18개), 유형별 매출 비중 4개 (sh_distant 원양, sh_coastal 연근해양식, sh_surimi 가공_연육,
  sh_proc_other 가공_기타; FY2021), log_assets, debt_ratio. 관심 시차는 달력일 기준, 거래일에 붙인다.
교차검증: 월 단위 확장 창 (cv_first_test_month_firm부터). 비교: 관심 제외, 관심 날짜 셔플 (n_shuffle_firm회).
SHAP: 전체 행으로 학습한 최종 모형의 주효과와 상호작용 (기업 수가 11개라 causal forest는 하지 않음).
관심×비중 단순 회귀: AR = a + b·z + c·share + d·z×share, z = 관심 변수 / 2019–2022 표준편차.
  SE는 날짜 군집. 우연 비교: 관심 날짜 셔플 n_perm_regression회의 |d| 분포로 순열 p값.
추가 (T13): 관심 주효과 AR = a + b·z, 그리고 SHAP 상호작용 1위인 규모와의 상호작용 AR = a + b·z + c·la + d·z×la
  (la = 표준화 로그 자산). 같은 날짜 군집 SE와 셔플 순열 p.
산출: output/discovery/T08–T13, F04–F05. 실행: python -m src.05_discover.firm_b (극단일 제외: --exclude-e1)
"""
from __future__ import annotations

import importlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm

c = importlib.import_module("src.05_discover.common")
D = c.D
CHARS = list(c.SHARES) + ["log_assets", "debt_ratio"]
REG_ATT = ["abn_search_l0", "abn_search_l1", "abn_search_cum7", "abn_news_l0", "abn_news_l1", "abn_news_cum7"]


def build(ar: pd.DataFrame, a: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    af, acols = c.attention_features(a)
    x = ar.merge(af, on="date", how="left", validate="many_to_one")
    assert x[acols].notna().all().all()
    x = c.drop_window(x)  # 극단일 제외가 켜졌을 때만 (--exclude-e1)
    return x.sort_values(["date", "stock_code"]).reset_index(drop=True), acols


def cv(x, feats):
    pred, bench = np.full(len(x), np.nan), np.full(len(x), np.nan)
    rows = []
    for tr, te, m in c.monthly_folds(x.date, D["cv_first_test_month_firm"]):
        mdl = lgb.LGBMRegressor(random_state=c.SEED, **D["lgbm_firm"])
        mdl.fit(x.iloc[tr][feats], x.ar.iloc[tr])
        pred[te] = mdl.predict(x.iloc[te][feats])
        bench[te] = x.ar.iloc[tr].mean()
        y = x.ar.iloc[te].to_numpy()
        rows.append({"test_month": m, "n_train": len(tr), "n_test": len(te), "r2_oos": c.oos_r2(y, pred[te], bench[te])})
    ok = ~np.isnan(pred)
    y = x.ar.to_numpy()[ok]
    return pd.DataFrame(rows), {"n_oos": int(ok.sum()), "mse": float(np.mean((y - pred[ok]) ** 2)),
                                "r2_oos": c.oos_r2(y, pred[ok], bench[ok]), "corr": float(np.corrcoef(y, pred[ok])[0, 1])}


def interaction_coef(y, z, s):
    X = np.column_stack([np.ones_like(z), z, s, z * s])
    return np.linalg.lstsq(X, y, rcond=None)[0][3]


def main() -> None:
    rng = np.random.default_rng(c.SEED + 2)
    out = c.out_dir()
    a = c.attention_daily()
    betas, ar = c.firm_frame()
    betas.to_csv(out / "T08_firmB_market_model_betas.csv", index=False, encoding="utf-8-sig")
    x, acols = build(ar, a)
    feats = acols + CHARS
    print(f"분석 B 표본: {len(x):,}행, 기업 {x.stock_code.nunique()}, {x.date.min().date()} ~ {x.date.max().date()}")

    # 1. 교차검증
    fm, s_full = cv(x, feats)
    _, s_no = cv(x, CHARS)
    sh = []
    for r in range(D["n_shuffle_firm"]):
        xs, _ = build(ar, c.shuffle_attention(a, rng))
        _, s = cv(xs, feats)
        sh.append({**s, "rep": r})
    sh = pd.DataFrame(sh)
    p_shuffle = float((1 + (sh.r2_oos >= s_full["r2_oos"]).sum()) / (1 + len(sh)))
    perf = pd.DataFrame([{"model": "full", **s_full, "p_shuffle_r2_ge_full": p_shuffle},
                         {"model": "no_attention", **s_no},
                         {"model": "shuffled_mean", "r2_oos": sh.r2_oos.mean(), "corr": sh["corr"].mean(), "mse": sh.mse.mean()},
                         {"model": "shuffled_max", "r2_oos": sh.r2_oos.max(), "corr": sh["corr"].max(), "mse": sh.mse.min()}])
    perf.to_csv(out / "T09_firmB_cv_performance.csv", index=False, encoding="utf-8-sig")
    fm.to_csv(out / "T09b_firmB_cv_by_month.csv", index=False, encoding="utf-8-sig")

    # 2. SHAP 주효과·상호작용 (전체 행), 셔플 모형 5개와 비교
    mdl = lgb.LGBMRegressor(random_state=c.SEED, **D["lgbm_firm"]).fit(x[feats], x.ar)
    ex = shap.TreeExplainer(mdl)
    sv = ex.shap_values(x[feats])
    imp = pd.Series(np.abs(sv).mean(axis=0), index=feats)
    shuf = []
    for r in range(5):
        xs, _ = build(ar, c.shuffle_attention(a, rng))
        ms = lgb.LGBMRegressor(random_state=c.SEED, **D["lgbm_firm"]).fit(xs[feats], xs.ar)
        shuf.append(pd.Series(np.abs(shap.TreeExplainer(ms).shap_values(xs[feats])).mean(axis=0), index=feats))
    shuf = pd.concat(shuf, axis=1)
    t10 = pd.DataFrame({"feature": feats, "mean_abs_shap": imp.values, "shuffled_mean": shuf.mean(axis=1).values,
                        "shuffled_max": shuf.max(axis=1).values})
    t10["is_attention"] = t10.feature.isin(acols)
    t10["ratio_to_shuffled_max"] = t10.mean_abs_shap / t10.shuffled_max
    t10 = t10.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t10.to_csv(out / "T10_firmB_shap_main.csv", index=False, encoding="utf-8-sig")
    iv = np.abs(ex.shap_interaction_values(x[feats])).mean(axis=0)
    pairs = [{"att_feature": feats[i], "other_feature": feats[j], "mean_abs_interaction": 2 * iv[i, j]}
             for i in range(len(feats)) for j in range(len(feats))
             if feats[i] in acols and feats[j] in CHARS]
    t11 = pd.DataFrame(pairs).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    t11.head(20).to_csv(out / "T11_firmB_shap_interactions.csv", index=False, encoding="utf-8-sig")

    # 3. 관심×비중 단순 회귀 + 셔플 순열 p
    sd = a[c.ATT].std()
    perms = [build(ar, c.shuffle_attention(a, rng))[0] for _ in range(D["n_perm_regression"])]
    rows = []
    for att in REG_ATT:
        base = att.split("_l")[0] if "_l" in att else att.replace("_cum7", "")
        scale = sd[base] * (np.sqrt(7) if att.endswith("cum7") else 1)  # 누적은 7일 합의 대략적 표준편차로 나눔
        z = x[att].to_numpy() / scale
        for sh_col, sh_name in c.SHARES.items():
            s = x[sh_col].to_numpy() / 100 if x[sh_col].max() > 1.5 else x[sh_col].to_numpy()
            X = pd.DataFrame({"z": z, "share": s, "z_x_share": z * s})
            res = sm.OLS(x.ar.to_numpy(), sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": x.date.dt.strftime("%Y%m%d").astype(int)})
            d_perm = np.array([interaction_coef(xp.ar.to_numpy(), xp[att].to_numpy() / scale, s) for xp in perms])
            d = res.params["z_x_share"]
            rows.append({"attention": att, "share": sh_col, "share_name": sh_name, "n": int(res.nobs),
                         "b_z": res.params["z"], "se_z": res.bse["z"], "d_interaction": d, "se_interaction": res.bse["z_x_share"],
                         "p_cluster": res.pvalues["z_x_share"],
                         "p_perm": float((1 + (np.abs(d_perm) >= abs(d)).sum()) / (1 + len(d_perm)))})
    t12 = pd.DataFrame(rows)
    t12.to_csv(out / "T12_firmB_attention_x_share_regressions.csv", index=False, encoding="utf-8-sig")

    # 4. 관심 주효과와 규모 상호작용 (T13)
    clus = {"groups": x.date.dt.strftime("%Y%m%d").astype(int)}
    la = ((x.log_assets - x.log_assets.mean()) / x.log_assets.std()).to_numpy()
    rows = []
    for att in REG_ATT:
        base = att.split("_l")[0] if "_l" in att else att.replace("_cum7", "")
        scale = sd[base] * (np.sqrt(7) if att.endswith("cum7") else 1)
        z = x[att].to_numpy() / scale
        r0 = sm.OLS(x.ar.to_numpy(), sm.add_constant(pd.DataFrame({"z": z}))).fit(cov_type="cluster", cov_kwds=clus)
        b_perm = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(xp)), xp[att].to_numpy() / scale]),
                                           xp.ar.to_numpy(), rcond=None)[0][1] for xp in perms])
        r1 = sm.OLS(x.ar.to_numpy(), sm.add_constant(pd.DataFrame({"z": z, "la": la, "z_x_la": z * la}))).fit(
            cov_type="cluster", cov_kwds=clus)
        d_perm = np.array([interaction_coef(xp.ar.to_numpy(), xp[att].to_numpy() / scale, la) for xp in perms])
        rows.append({"attention": att, "n": int(r0.nobs), "b_main": r0.params["z"], "se_main": r0.bse["z"],
                     "p_cluster_main": r0.pvalues["z"],
                     "p_perm_main": float((1 + (np.abs(b_perm) >= abs(r0.params["z"])).sum()) / (1 + len(b_perm))),
                     "d_z_x_logassets": r1.params["z_x_la"], "se_z_x_logassets": r1.bse["z_x_la"],
                     "p_cluster_size": r1.pvalues["z_x_la"],
                     "p_perm_size": float((1 + (np.abs(d_perm) >= abs(r1.params["z_x_la"])).sum()) / (1 + len(d_perm)))})
    t13 = pd.DataFrame(rows)
    t13.to_csv(out / "T13_firmB_attention_main_and_size.csv", index=False, encoding="utf-8-sig")

    plt = c.style()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(sh.r2_oos, bins=15, color=c.GRAY, label="관심 날짜 셔플 모형")
    ax.axvline(s_full["r2_oos"], color=c.BLUE, lw=2, label="실제 관심 모형")
    ax.axvline(s_no["r2_oos"], color=c.ORANGE, lw=2, ls="--", label="관심 변수 제외")
    ax.set_xlabel("표본 밖 R² (2021-07 ~ 2022-12, 월 단위 확장 창)")
    ax.set_ylabel("셔플 반복 수")
    ax.set_title("분석 B: 기업 비정상수익률 표본 밖 R², 실제 관심 대 날짜 셔플", fontsize=10, color=c.INK)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    c.save_fig(fig, "F04_firmB_oos_r2_vs_shuffle")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    t = t12.copy()
    t["lab"] = t.attention + " × " + t.share_name
    t = t.sort_values("d_interaction")
    yy = np.arange(len(t))
    ax.errorbar(t.d_interaction, yy, xerr=1.96 * t.se_interaction, fmt="o", ms=4, color=c.BLUE, ecolor=c.BLUE, elinewidth=1)
    ax.axvline(0, color=c.INK2, lw=0.8)
    ax.set_yticks(yy, t.lab, fontsize=7)
    ax.set_xlabel("상호작용 계수 d (AR / 관심 1SD × 비중 1)")
    ax.set_title("분석 B: 관심 × 매출 비중 상호작용 계수와 95% 구간 (날짜 군집 SE, 2021–2022)", fontsize=9, color=c.INK)
    fig.tight_layout()
    c.save_fig(fig, "F05_firmB_interaction_coefs")

    json.dump({"rows": len(x), "perf_full": s_full, "perf_no_attention": s_no, "shuffle_r2_mean": float(sh.r2_oos.mean()),
               "shuffle_r2_max": float(sh.r2_oos.max()), "p_shuffle": p_shuffle},
              open(out / "firmB_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 220)
    print(betas.round(4).to_string(index=False))
    print(perf.round(6).to_string(index=False))
    print(t10.round(6).to_string(index=False))
    print(t11.head(10).round(6).to_string(index=False))
    print(t12.round(5).to_string(index=False))
    print(t13.round(5).to_string(index=False))


if __name__ == "__main__":
    c.parse_args()
    main()
