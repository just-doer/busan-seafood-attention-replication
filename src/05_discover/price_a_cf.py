"""05_discover 분석 A-2: causal forest (econml CausalForestDML) — 연속 처치 abn_search의 효과 이질성.

표본: price_a.build()와 같음 (main_set=Y, 2019-01-15 ~ 2022-12-31, 공용 로더).
결과 Y = dlogp (로그 단가 변화). 처치 T = abn_search_l1 (전날 비정상 검색 관심).
  전날 값을 쓰는 이유: 위판은 대개 이른 아침에 열려, 같은 날 검색 관심은 경매 뒤에 쌓인 부분이 섞인다 (분석 설계 선택, h4_candidates에 적음).
조절변수 X (효과가 달라질 수 있는 특징): is_live(어종상태 10), month, dow, vol_shock, sp_mean_logp(어종×상태 평균 로그 단가),
  sp_mean_logkg(평균 로그 물량), abn_news_l1.
통제 W: abn_search_l2..l7, abn_news_l2..l7 (처치보다 앞선 관심).
교차적합: 달을 묶음으로 한 GroupKFold(3) (같은 달 행이 학습·평가에 나뉘지 않게). 하이퍼파라미터 고정.
우연 비교: 관심 날짜를 섞은 자료로 같은 모형을 한 번 더 추정해 ATE·조절변수 중요도·CATE 범위를 비교한다.
산출: output/discovery/T05–T07, F03. 실행: python -m src.05_discover.price_a_cf (극단일 제외: --exclude-e1)
"""
from __future__ import annotations

import importlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.model_selection import GroupKFold

c = importlib.import_module("src.05_discover.common")
pa = importlib.import_module("src.05_discover.price_a")

T = "abn_search_l1"
XCOLS = ["is_live", "month", "dow", "vol_shock", "sp_mean_logp", "sp_mean_logkg", "abn_news_l1"]
WCOLS = [f"abn_search_l{k}" for k in range(2, 8)] + [f"abn_news_l{k}" for k in range(2, 8)]


def prep(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x["is_live"] = (x.state_code.astype(str) == "10").astype(float)
    g = x.groupby("series", observed=True)
    x["sp_mean_logp"] = g.logp.transform("mean")
    x["sp_mean_logkg"] = g.logkg.transform("mean")
    x["month_id"] = x.date.dt.year * 12 + x.date.dt.month
    return x


def fit(x: pd.DataFrame, seed: int) -> CausalForestDML:
    nuis = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
    est = CausalForestDML(model_y=lgb.LGBMRegressor(**nuis), model_t=lgb.LGBMRegressor(**nuis), discrete_treatment=False,
                          cv=GroupKFold(n_splits=3), n_estimators=400, min_samples_leaf=200, max_samples=0.3,
                          random_state=seed)
    est.fit(x.dlogp.to_numpy(), x[T].to_numpy(), X=x[XCOLS].to_numpy(), W=x[WCOLS].to_numpy(),
            groups=x.month_id.to_numpy())
    return est


def report(est, x: pd.DataFrame, label: str) -> tuple[dict, pd.DataFrame, np.ndarray]:
    X = x[XCOLS].to_numpy()
    ate = est.ate(X)
    lo, hi = est.ate_interval(X, alpha=0.05)
    cate = est.effect(X)
    imp = pd.DataFrame({"model": label, "moderator": XCOLS, "importance": est.feature_importances_})
    sd = x[T].std()
    return ({"model": label, "ate_per_unit": float(ate), "ate_ci_low": float(lo), "ate_ci_high": float(hi),
             "sd_treatment": float(sd), "ate_per_sd": float(ate * sd),
             "cate_p10": float(np.percentile(cate, 10)), "cate_p50": float(np.percentile(cate, 50)),
             "cate_p90": float(np.percentile(cate, 90)), "cate_sd": float(cate.std()), "n": len(x)},
            imp, cate)


def main() -> None:
    rng = np.random.default_rng(c.SEED + 1)
    out = c.out_dir()
    a = c.attention_daily()
    p = c.price_frame()
    x, _ = pa.build(p, a)
    x = prep(x)
    print(f"causal forest 표본 {len(x):,}행, 처치 {T}, 조절 {XCOLS}", flush=True)
    est = fit(x, c.SEED)
    s_real, imp_real, cate = report(est, x, "actual")
    print("  실제 관심 추정 끝", flush=True)

    xs, _ = pa.build(p, c.shuffle_attention(a, rng))
    xs = prep(xs)
    est_s = fit(xs, c.SEED)
    s_shuf, imp_shuf, cate_s = report(est_s, xs, "shuffled")
    print("  셔플 관심 추정 끝", flush=True)

    pd.DataFrame([s_real, s_shuf]).to_csv(out / "T05_priceA_cf_ate.csv", index=False, encoding="utf-8-sig")
    imp = imp_real.merge(imp_shuf[["moderator", "importance"]].rename(columns={"importance": "importance_shuffled"}),
                         on="moderator").sort_values("importance", ascending=False)
    imp.to_csv(out / "T06_priceA_cf_moderators.csv", index=False, encoding="utf-8-sig")

    # 조절변수별 CATE: 4분위(이산 변수는 값)로 나눠 평균 CATE와 95% 구간
    rows = []
    X, Xs = x[XCOLS].to_numpy(), xs[XCOLS].to_numpy()
    # 상위 3개 + h4 후보(P2–P4)에 쓰인 조절변수는 순위와 관계없이 항상 (원래 실행에서는 상위 3개가 이 셋과 같음)
    for m in list(dict.fromkeys(imp.moderator.head(3).tolist() + ["vol_shock", "abn_news_l1", "month"])):
        v = x[m]
        grp = v if v.nunique() <= 12 else pd.qcut(v, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        for lab, idx in pd.Series(range(len(x))).groupby(grp.to_numpy(), observed=True):
            ii = idx.to_numpy()
            lo, hi = est.ate_interval(X[ii], alpha=0.05)
            lo_s, hi_s = est_s.ate_interval(Xs[ii], alpha=0.05)
            rows.append({"moderator": m, "group": str(lab), "n": len(ii), "x_mean": float(v.iloc[ii].mean()),
                         "cate_mean": float(cate[ii].mean()), "ci_low": float(lo), "ci_high": float(hi),
                         "cate_mean_shuffled": float(cate_s[ii].mean()), "ci_low_shuffled": float(lo_s),
                         "ci_high_shuffled": float(hi_s)})
    t7 = pd.DataFrame(rows)
    t7.to_csv(out / "T07_priceA_cf_cate_by_moderator.csv", index=False, encoding="utf-8-sig")

    plt = c.style()
    top = imp.moderator.head(3).tolist()
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True)
    for ax, m in zip(axes, top):
        d = t7[t7.moderator == m]
        xs_ = np.arange(len(d))
        ax.errorbar(xs_ - 0.15, d.cate_mean, yerr=[d.cate_mean - d.ci_low, d.ci_high - d.cate_mean], fmt="o", ms=4,
                    color=c.BLUE, elinewidth=1, label="실제 관심")
        ax.errorbar(xs_ + 0.15, d.cate_mean_shuffled, yerr=[d.cate_mean_shuffled - d.ci_low_shuffled,
                    d.ci_high_shuffled - d.cate_mean_shuffled], fmt="s", ms=4, color=c.GRAY, elinewidth=1, label="날짜 셔플")
        ax.axhline(0, color=c.INK2, lw=0.8)
        ax.set_xticks(xs_, d.group, fontsize=7)
        ax.set_title(m, fontsize=9, color=c.INK)
    axes[0].set_ylabel("평균 CATE (dlogp / abn_search 1단위)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("분석 A: 전날 비정상 검색 관심의 효과와 95% 구간, 상위 조절변수 구간별 (2019–2022)", fontsize=10, color=c.INK)
    fig.tight_layout()
    c.save_fig(fig, "F03_priceA_cf_cate_by_moderator")

    json.dump({"actual": s_real, "shuffled": s_shuf}, open(out / "priceA_cf_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    pd.set_option("display.width", 200)
    print(pd.DataFrame([s_real, s_shuf]).round(6).to_string(index=False))
    print(imp.round(4).to_string(index=False))
    print(t7.round(6).to_string(index=False))


if __name__ == "__main__":
    c.parse_args()
    main()
