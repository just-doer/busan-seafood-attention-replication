"""05_discover 분석 A: 가격 — LightGBM 월 단위 시계열 교차검증, 관심 날짜 셔플 비교, SHAP.

표본: main_set=Y 어종×어종상태 (116개), 2019–2022 일별 (공용 로더). 목표: dlogp (로그 단가 − 직전 거래일 로그 단가).
특징: abn_news·abn_search 0..7일 시차와 7일 누적 (18개), species_id·state_id(어종·어종상태 정수 번호), month, dow, vol_shock.
교차검증: 시험 달마다 그 이전 모든 달로 학습 (config discover.cv_first_test_month_price부터). 표본 밖 R²는 학습 평균 대비.
비교 모형: ① 전체 ② 관심 변수 제외 ③ 관심 날짜 셔플 (n_shuffle_price회; 관심 두 계열을 같은 순열로 날짜를 섞은 뒤 시차 재계산).
SHAP: 전체 표본으로 학습한 최종 모형. 주효과 = 평균 |SHAP| (2만 행 표본), 상호작용 = SHAP 상호작용값 (2천 행 표본).
  같은 절차를 셔플 관심 모형(5회)에도 적용해 관심 변수 중요도의 우연 수준과 비교한다.
산출: output/discovery/T01–T04, F01–F02. 실행: python -m src.05_discover.price_a
극단일 제외 강건성: python -m src.05_discover.price_a --exclude-e1 (output/discovery/excl_E1window/, common.enable_exclusion)
"""
from __future__ import annotations

import importlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

c = importlib.import_module("src.05_discover.common")
D = c.D
BASE = ["species_id", "state_id", "month", "dow", "vol_shock"]  # 어종·어종상태는 정수 번호 (SHAP 상호작용이 문자열 범주를 받지 못함)


def build(p: pd.DataFrame, a: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    af, acols = c.attention_features(a)
    x = p.merge(af, on="date", how="left", validate="many_to_one")
    x = x[x[acols].notna().all(axis=1)].reset_index(drop=True)  # 2019-01-15부터 (abn 첫 7일 결측 + 시차 7일)
    x = c.drop_window(x)  # 극단일 제외가 켜졌을 때만 (--exclude-e1)
    x["species_id"] = x.species_code.cat.codes.astype(int)  # 번호 순서는 의미 없음 (트리 분할 기준으로만)
    x["state_id"] = x.state_code.cat.codes.astype(int)
    return x, acols


def cv(x: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    folds = c.monthly_folds(x.date, D["cv_first_test_month_price"])
    pred = np.full(len(x), np.nan)
    bench = np.full(len(x), np.nan)
    rows = []
    for tr, te, m in folds:
        mdl = lgb.LGBMRegressor(random_state=c.SEED, **D["lgbm"])
        mdl.fit(x.iloc[tr][feats], x.dlogp.iloc[tr])
        pred[te] = mdl.predict(x.iloc[te][feats])
        bench[te] = x.dlogp.iloc[tr].mean()
        y = x.dlogp.iloc[te].to_numpy()
        rows.append({"test_month": m, "n_train": len(tr), "n_test": len(te),
                     "mse": float(np.mean((y - pred[te]) ** 2)), "r2_oos": c.oos_r2(y, pred[te], bench[te])})
    return pd.DataFrame(rows), pred, bench


def summarize(x, pred, bench) -> dict:
    ok = ~np.isnan(pred)
    y = x.dlogp.to_numpy()[ok]
    return {"n_oos": int(ok.sum()), "mse": float(np.mean((y - pred[ok]) ** 2)), "r2_oos": c.oos_r2(y, pred[ok], bench[ok]),
            "corr": float(np.corrcoef(y, pred[ok])[0, 1])}


def fit_full(x, feats):
    mdl = lgb.LGBMRegressor(random_state=c.SEED, **D["lgbm"])
    mdl.fit(x[feats], x.dlogp)
    return mdl


def shap_main(mdl, X: pd.DataFrame) -> pd.Series:
    sv = shap.TreeExplainer(mdl).shap_values(X)
    return pd.Series(np.abs(sv).mean(axis=0), index=X.columns), sv


def main() -> None:
    rng = np.random.default_rng(c.SEED)
    out = c.out_dir()
    a = c.attention_daily()
    p = c.price_frame()
    x, acols = build(p, a)
    feats = BASE + acols
    print(f"분석 A 표본: {len(x):,}행, 계열 {x.series.nunique()}, {x.date.min().date()} ~ {x.date.max().date()}, 특징 {len(feats)}")

    # 1. 교차검증: 전체 / 관심 제외 / 셔플
    res, perf = {}, []
    f_full, pred_full, bench = cv(x, feats)
    res["full"] = summarize(x, pred_full, bench)
    f_noatt, pred_no, _ = cv(x, BASE)
    res["no_attention"] = summarize(x, pred_no, bench)
    sh = []
    for r in range(D["n_shuffle_price"]):
        xs, _ = build(p, c.shuffle_attention(a, rng))
        assert len(xs) == len(x)
        _, ps, bs = cv(xs, feats)
        s = summarize(xs, ps, bs)
        s["rep"] = r
        sh.append(s)
        print(f"  셔플 {r + 1}/{D['n_shuffle_price']}: R²_oos {s['r2_oos']:.5f}", flush=True)
    sh = pd.DataFrame(sh)
    for k, v in res.items():
        perf.append({"model": k, **v})
    perf.append({"model": "shuffled_mean", "n_oos": int(sh.n_oos.iloc[0]), "mse": sh.mse.mean(), "r2_oos": sh.r2_oos.mean(),
                 "corr": sh["corr"].mean()})
    perf.append({"model": "shuffled_max", "n_oos": int(sh.n_oos.iloc[0]), "mse": sh.mse.min(), "r2_oos": sh.r2_oos.max(),
                 "corr": sh["corr"].max()})
    perf = pd.DataFrame(perf)
    p_shuffle = float((1 + (sh.r2_oos >= res["full"]["r2_oos"]).sum()) / (1 + len(sh)))
    perf["p_shuffle_r2_ge_full"] = np.where(perf.model == "full", p_shuffle, np.nan)
    perf.to_csv(out / "T01_priceA_cv_performance.csv", index=False, encoding="utf-8-sig")
    fm = f_full.merge(f_noatt[["test_month", "r2_oos"]].rename(columns={"r2_oos": "r2_oos_no_attention"}), on="test_month")
    fm.to_csv(out / "T02_priceA_cv_by_month.csv", index=False, encoding="utf-8-sig")
    sh.to_csv(out / "T02b_priceA_shuffle_reps.csv", index=False, encoding="utf-8-sig")

    # 2. SHAP (최종 모형: 2019-01-15 ~ 2022-12-31 전체)
    mdl = fit_full(x, feats)
    samp = x.sample(n=min(20000, len(x)), random_state=c.SEED)
    imp, sv = shap_main(mdl, samp[feats])
    shuf_imp = []
    for r in range(5):
        xs, _ = build(p, c.shuffle_attention(a, rng))
        ms = fit_full(xs, feats)
        si, _ = shap_main(ms, xs.loc[samp.index, feats])
        shuf_imp.append(si)
    shuf_imp = pd.concat(shuf_imp, axis=1)
    t3 = pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values,
                       "shuffled_mean": shuf_imp.mean(axis=1).values, "shuffled_max": shuf_imp.max(axis=1).values})
    t3["is_attention"] = t3.feature.isin(acols)
    t3["ratio_to_shuffled_max"] = t3.mean_abs_shap / t3.shuffled_max
    t3 = t3.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t3["rank"] = np.arange(1, len(t3) + 1)
    t3.to_csv(out / "T03_priceA_shap_main.csv", index=False, encoding="utf-8-sig")

    small = samp.sample(n=2000, random_state=c.SEED)
    iv = shap.TreeExplainer(mdl).shap_interaction_values(small[feats])
    mi = np.abs(iv).mean(axis=0)
    pairs = []
    for i, fi in enumerate(feats):
        for j, fj in enumerate(feats):
            if j <= i or not ((fi in acols) or (fj in acols)):
                continue
            pairs.append({"att_feature": fi if fi in acols else fj, "other_feature": fj if fi in acols else fi,
                          "mean_abs_interaction": 2 * mi[i, j]})
    t4 = pd.DataFrame(pairs).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    t4["other_is_attention"] = t4.other_feature.isin(acols)
    t4.head(30).to_csv(out / "T04_priceA_shap_interactions.csv", index=False, encoding="utf-8-sig")

    # 3. 의존도 그림: 관심 변수 SHAP 상위 4개
    plt = c.style()
    top = t3[t3.is_attention].feature.head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
    for ax, f in zip(axes.ravel(), top):
        j = feats.index(f)
        xv, yv = samp[f].to_numpy(), sv[:, j]
        ax.scatter(xv, yv, s=3, color=c.BLUE, alpha=0.25, linewidths=0)
        q = pd.qcut(xv, 20, duplicates="drop")
        b = pd.DataFrame({"q": q, "x": xv, "y": yv}).groupby("q", observed=True).mean()
        ax.plot(b.x, b.y, color=c.ORANGE, lw=2, label="20분위 평균")
        ax.axhline(0, color=c.GRAY, lw=0.8)
        ax.set_title(f, fontsize=9, color=c.INK)
        ax.set_xlabel("비정상 관심 값")
    axes[0, 0].set_ylabel("SHAP (dlogp 기여)")
    axes[1, 0].set_ylabel("SHAP (dlogp 기여)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("분석 A: 관심 변수 값에 따른 SHAP 기여 (2019–2022, 2만 행 표본)", fontsize=10, color=c.INK)
    fig.text(0.01, -0.01, "점: 개별 관측 / 선: 관심 값 20분위 구간별 평균. 축 범위는 극단값에 끌려갈 수 있음.", fontsize=7, color=c.INK2)
    fig.tight_layout()
    c.save_fig(fig, "F01_priceA_shap_dependence")

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(sh.r2_oos, bins=10, color=c.GRAY, label="관심 날짜 셔플 모형")
    ax.axvline(res["full"]["r2_oos"], color=c.BLUE, lw=2, label="실제 관심 모형")
    ax.axvline(res["no_attention"]["r2_oos"], color=c.ORANGE, lw=2, ls="--", label="관심 변수 제외")
    ax.set_xlabel("표본 밖 R² (2020-01 ~ 2022-12, 월 단위 확장 창)")
    ax.set_ylabel("셔플 반복 수")
    ax.set_title("분석 A: 표본 밖 R², 실제 관심 대 날짜 셔플", fontsize=10, color=c.INK)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    c.save_fig(fig, "F02_priceA_oos_r2_vs_shuffle")

    json.dump({"rows": len(x), "series": int(x.series.nunique()), "features": feats, "perf": res,
               "shuffle_r2_mean": float(sh.r2_oos.mean()), "shuffle_r2_max": float(sh.r2_oos.max()), "p_shuffle": p_shuffle,
               "top_attention_shap": top},
              open(out / "priceA_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    pd.set_option("display.width", 200)
    print(perf.round(6).to_string(index=False))
    print(t3.head(15).round(6).to_string(index=False))
    print(t4.head(10).round(6).to_string(index=False))


if __name__ == "__main__":
    c.parse_args()
    main()
