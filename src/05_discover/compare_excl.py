"""05_discover: 극단일 제외(2021-04-06 ~ 04-20) 결과를 원래 결과와 후보 패턴(P1–P7)별로 나란히 놓는다.

입력: output/discovery/ 의 원래 표(T01–T13)와 output/discovery/excl_E1window/ 의 같은 표 (데이터 파일은 읽지 않음).
먼저 돌릴 것: python -m src.05_discover.{price_a,price_a_cf,firm_b} 와 각 --exclude-e1.
산출: output/discovery/T14_exclusion_comparison.csv (후보, 지표, 원래, 제외). 실행: python -m src.05_discover.compare_excl
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

c = importlib.import_module("src.05_discover.common")
BASE = c.OUT
EXCL = c.OUT / c.EXCL_DIRNAME


def metrics(d) -> list[tuple[str, str, float]]:
    t = lambda n: pd.read_csv(next(d.glob(f"{n}_*.csv")))  # noqa: E731
    r = []
    add = lambda p, m, v: r.append((p, m, float(v) if v is not None else np.nan))  # noqa: E731

    # P1: 가격 표본 밖 성능
    perf = t("T01").set_index("model")
    by_m = t("T02")
    add("P1", "A 표본 밖 R² 관심 포함", perf.loc["full", "r2_oos"])
    add("P1", "A 표본 밖 R² 관심 제외", perf.loc["no_attention", "r2_oos"])
    add("P1", "A 표본 밖 R² 셔플 평균", perf.loc["shuffled_mean", "r2_oos"])
    add("P1", "A 셔플 p", perf.loc["full", "p_shuffle_r2_ge_full"])
    add("P1", "A 관심 포함이 나은 시험 달 수 (/36)", (by_m.r2_oos > by_m.r2_oos_no_attention).sum())
    add("P1", "A 표본 밖 N", perf.loc["full", "n_oos"])

    # P2: 물량 충격 상호작용
    t4, mod = t("T04"), t("T06").set_index("moderator")
    t7 = t("T07")
    add("P2", "A SHAP 관심 상호작용 상위 10개 중 × vol_shock 개수", (t4.head(10).other_feature == "vol_shock").sum())
    add("P2", "CF 조절 중요도 vol_shock (실제)", mod.loc["vol_shock", "importance"])
    add("P2", "CF 조절 중요도 vol_shock (셔플)", mod.loc["vol_shock", "importance_shuffled"])
    q1 = t7[(t7.moderator == "vol_shock") & (t7.group == "Q1")]
    add("P2", "CF CATE vol_shock Q1", q1.cate_mean.iloc[0] if len(q1) else None)
    add("P2", "CF CATE vol_shock Q1 셔플", q1.cate_mean_shuffled.iloc[0] if len(q1) else None)
    add("P2", "CF CATE vol_shock Q1 구간이 0 포함 (1=예)", (q1.ci_low.iloc[0] <= 0 <= q1.ci_high.iloc[0]) if len(q1) else None)

    # P3: 월 조절
    add("P3", "CF 조절 중요도 month (실제)", mod.loc["month", "importance"])
    add("P3", "CF 조절 중요도 month (셔플)", mod.loc["month", "importance_shuffled"])
    mm = t7[t7.moderator == "month"].assign(g=lambda v: v.group.astype(str))
    for g in ("11", "12", "5"):
        row = mm[mm.g == g]
        add("P3", f"CF CATE {g}월", row.cate_mean.iloc[0] if len(row) else None)
    add("P3", "CF month 구간 중 0 미포함 개수", ((mm.ci_low > 0) | (mm.ci_high < 0)).sum() if len(mm) else None)
    ate = t("T05").set_index("model")
    add("P3", "CF ATE (실제, 단위당)", ate.loc["actual", "ate_per_unit"])
    add("P3", "CF ATE 95% 하한", ate.loc["actual", "ate_ci_low"])
    add("P3", "CF ATE 95% 상한", ate.loc["actual", "ate_ci_high"])

    # P4: 뉴스 관심 조절
    add("P4", "CF 조절 중요도 abn_news_l1 (실제)", mod.loc["abn_news_l1", "importance"])
    add("P4", "CF 조절 중요도 abn_news_l1 (셔플)", mod.loc["abn_news_l1", "importance_shuffled"])
    nq = t7[t7.moderator == "abn_news_l1"].sort_values("group")
    for g in ("Q1", "Q4"):
        row = nq[nq.group == g]
        add("P4", f"CF CATE abn_news_l1 {g}", row.cate_mean.iloc[0] if len(row) else None)
    add("P4", "CF CATE abn_news_l1 사분위 단조 증가 (1=예)", bool(np.all(np.diff(nq.cate_mean.to_numpy()) > 0)) if len(nq) == 4 else None)
    t3 = t("T03").set_index("feature")
    add("P4", "A SHAP abn_news_l1 / 셔플 최댓값", t3.loc["abn_news_l1", "ratio_to_shuffled_max"])

    # P5: 기업 관심 주효과
    bp = t("T09").set_index("model")
    t10 = t("T10").reset_index(drop=True)
    t13 = t("T13").set_index("attention")
    add("P5", "B 표본 밖 R² 관심 포함", bp.loc["full", "r2_oos"])
    add("P5", "B 표본 밖 R² 관심 제외", bp.loc["no_attention", "r2_oos"])
    add("P5", "B 표본 밖 R² 셔플 평균", bp.loc["shuffled_mean", "r2_oos"])
    add("P5", "B 셔플 p", bp.loc["full", "p_shuffle_r2_ge_full"])
    add("P5", "B SHAP abn_search_l0 순위", t10.index[t10.feature == "abn_search_l0"][0] + 1)
    add("P5", "B SHAP abn_search_l0 / 셔플 최댓값", t10.set_index("feature").loc["abn_search_l0", "ratio_to_shuffled_max"])
    add("P5", "B 관심 셔플 최댓값 초과 관심 변수 수", ((t10.is_attention) & (t10.ratio_to_shuffled_max > 1)).sum())
    add("P5", "B 주효과 음(−) 지표 수 (/6)", (t13.b_main < 0).sum())
    for a in ("abn_news_l1", "abn_search_l1", "abn_news_l0"):
        add("P5", f"B 주효과 {a} 계수", t13.loc[a, "b_main"])
        add("P5", f"B 주효과 {a} 날짜 군집 p", t13.loc[a, "p_cluster_main"])
        add("P5", f"B 주효과 {a} 순열 p", t13.loc[a, "p_perm_main"])

    # P6: 규모 상호작용
    t11 = t("T11")
    add("P6", "B SHAP 관심×특성 상위 10개 중 × log_assets 개수", (t11.head(10).other_feature == "log_assets").sum())
    add("P6", "B 관심×로그 자산 양(+) 지표 수 (/6)", (t13.d_z_x_logassets > 0).sum())
    for a in ("abn_news_l1", "abn_news_l0", "abn_search_l1", "abn_news_cum7"):
        add("P6", f"B 관심×로그 자산 {a} 계수", t13.loc[a, "d_z_x_logassets"])
        add("P6", f"B 관심×로그 자산 {a} 날짜 군집 p", t13.loc[a, "p_cluster_size"])
        add("P6", f"B 관심×로그 자산 {a} 순열 p", t13.loc[a, "p_perm_size"])

    # P7: 매출 비중 상호작용
    t12 = t("T12")
    co = t12[t12.share == "sh_coastal"].set_index("attention")
    add("P7", "B 관심×연근해양식 음(−) 지표 수 (/6)", (co.d_interaction < 0).sum())
    for a in ("abn_search_cum7", "abn_news_cum7"):
        add("P7", f"B {a}×연근해양식 계수", co.loc[a, "d_interaction"])
        add("P7", f"B {a}×연근해양식 날짜 군집 p", co.loc[a, "p_cluster"])
        add("P7", f"B {a}×연근해양식 순열 p", co.loc[a, "p_perm"])
    add("P7", "B 관심×원양·가공_기타 양(+) 개수 (/12)",
        (t12[t12.share.isin(["sh_distant", "sh_proc_other"])].d_interaction > 0).sum())
    add("P7", "B 관심×비중 24개 중 날짜 군집 p<0.05 개수", (t12.p_cluster < 0.05).sum())
    add("P7", "B 관심×비중 24개 순열 p 최솟값", t12.p_perm.min())
    return r


def main() -> None:
    o = pd.DataFrame(metrics(BASE), columns=["candidate", "metric", "original"])
    e = pd.DataFrame(metrics(EXCL), columns=["candidate", "metric", "excluded_2021_04_06_to_20"])
    t = o.merge(e, on=["candidate", "metric"], how="left", validate="one_to_one")
    assert len(t) == len(e)
    t.to_csv(BASE / "T14_exclusion_comparison.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.5g}"))


if __name__ == "__main__":
    main()
