"""07_robust 요약표 T49: 강건성 점검마다 사전등록 판정 규칙(logs/deviations.md, src/06_confirm/verdicts.py와 같은 규칙)을
그 점검의 추정치에 그대로 적용하면 어떤 결론이 나오는지, 그리고 확인 단계 판정(T32)과 같은지를 적는다.
보조 분석이므로 사전등록 판정은 바뀌지 않는다. 산출: T49_robust_summary.csv. 실행: python -m src.07_robust.summary (price·firm 뒤)
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

rc = importlib.import_module("src.07_robust.common")
c = rc.c
A = rc.ALPHA


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(rc.OUT / f"{name}.csv")


def prereg() -> dict[str, str]:
    t = pd.read_csv(c.OUT / "T32_verdicts.csv")
    return {r.hypothesis.split()[0]: r.verdict for r in t.itertuples()}


def h1_v(d: pd.DataFrame) -> tuple[str, str]:
    h = d[d.test == "H1"].copy()
    h["p_holm"] = c.holm(h.p_two_sided.tolist())
    ok = ((h.coef < 0) & (h.p_holm < A)).any()
    return ("지지" if ok else "지지 안 됨",
            "; ".join(f"{r.attention} {r.coef:+.5f} (SE {r.se:.5f}, Holm p {r.p_holm:.3f})" for r in h.itertuples()))


def h4_v(d: pd.DataFrame) -> tuple[str, str]:
    h = d[d.test == "H4"]
    if (h.p_tost < A).all():
        v = "지지"
    elif (h.tost_component == "경계 밖(효과 있음)").any():
        v = "기각(효과 있음)"
    else:
        v = "지지 안 됨(정밀도 부족)"
    return v, "; ".join(f"{r.attention} 90% CI [{r.ci90_lo:+.5f}, {r.ci90_hi:+.5f}], p_TOST {r.p_tost:.3f}, 최소 경계 {r.min_equiv_bound:.4f}"
                        for r in h.itertuples())


def firm_v(t: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """t: 한 점검의 기업 행 (test별로 관심 변수 6개, 사건 CAR 4개)."""
    t = t.copy()
    for test in t.test.unique():
        m = t.test == test
        t.loc[m, "p_holm"] = c.holm(t.loc[m, "p_cluster"].tolist())
    ev = t[t.test == "H2a_event_portfolio_CAR"]
    g = {k: t[t.test == k] for k in ["H2b_main_effect", "H2c_x_coastal_share", "H3_x_S", "H5b_outside_windows", "H6_x_logassets"]}
    a1 = ((ev.coef < 0) & (ev.p_holm < A)).any()
    a2 = ((g["H2b_main_effect"].coef < 0) & (g["H2b_main_effect"].p_holm < A)).any()
    b1 = ((g["H2c_x_coastal_share"].coef < 0) & (g["H2c_x_coastal_share"].p_holm < A)).any()
    one = a1 or a2
    h2 = "지지" if (one and b1) else ("지지 안 됨 (부분: ①만)" if one else ("지지 안 됨 (부분: ②만)" if b1 else "지지 안 됨"))
    s = g["H3_x_S"]
    f_ok = ((s.coef > 0) & (s.p_holm < A) & (s.base_b_S0 < 0)).any()
    a_ok = (ev.p_cluster < A).all()
    b_ok = (g["H5b_outside_windows"].p_holm >= A).all()
    h5 = "지지" if (a_ok and b_ok) else ("지지 안 됨 (부분: 사건 CAR만)" if a_ok else ("지지 안 됨 (부분: 창 밖 무관계만)" if b_ok else "지지 안 됨"))
    r6 = g["H6_x_logassets"][g["H6_x_logassets"].attention == "abn_news_cum7"].iloc[0]
    return {
        "H2": (h2, f"사건 CAR Holm p 최소 {ev.p_holm.min():.3f}; 주효과 음(−)·Holm<0.05 {int(((g['H2b_main_effect'].coef < 0) & (g['H2b_main_effect'].p_holm < A)).sum())}개; "
                   f"×연근해양식 음(−)·Holm<0.05 {int(((g['H2c_x_coastal_share'].coef < 0) & (g['H2c_x_coastal_share'].p_holm < A)).sum())}개"),
        "H3": ("기업 부분 지지" if f_ok else "기업 부분 지지 안 됨",
               f"z×S 양(+)·Holm<0.05 {int(((s.coef > 0) & (s.p_holm < A)).sum())}개, 음(−)·Holm<0.05 {int(((s.coef < 0) & (s.p_holm < A)).sum())}개"),
        "H5": (h5, f"사건 CAR p<0.05 {int((ev.p_cluster < A).sum())}/4; 창 밖 최소 Holm p {g['H5b_outside_windows'].p_holm.min():.3f}"),
        "H6": ("지지" if (r6.coef > 0 and r6.p_cluster < A) else "지지 안 됨", f"abn_news_cum7×로그자산 {r6.coef:+.5f} (SE {r6.se:.5f}, p {r6.p_cluster:.3f})"),
    }


def main() -> None:
    pv = prereg()
    pv["H3_firm"] = "기업 부분 지지 안 됨"
    pv["H3_price"] = "가격 부분 지지 안 됨"
    rows = []

    def add(check, label, hyp, v, detail, key=None):
        ref = pv.get(key or hyp)
        rows.append({"check": check, "check_label": label, "hypothesis": hyp, "implied_result": v, "detail": detail,
                     "preregistered_result": ref, "same_as_preregistered": (v == ref) if ref is not None else np.nan})

    # 가격 쪽 H1·H4
    for name, check, label in [("T40_winsor_H1_H4", "1_winsor_1_99", "① dlogp 1%/99% 윈저라이즈"),
                               ("T41_weekly_H1_H4", "2_weekly_national", "② 주간 집계 (관심 이번 주+지난주)"),
                               ("T43_pooled_H1_H4", "4_pooled_states", "④ 어종상태 합산 패널"),
                               ("T44_nnews_all_price", "5_news_n_news_all", "⑤ 뉴스 지표 n_news(전체)"),
                               ("T45_placebo_frozen", "6a_placebo_frozen", "⑥a 위약: 냉동 어종 (기대: 효과 없음)")]:
        d = rd(name)
        d = d[d.check == check]
        k = "placebo" if check.startswith("6a") else None  # 위약은 가설 검정이 아니므로 사전등록 판정과 비교하지 않는다
        add(check, label, "H1", *h1_v(d), key=k)
        add(check, label, "H4", *h4_v(d), key=k)
    # ③ 부산
    b = rd("T42_busan_vs_other_weekly")
    for test in ("H1", "H4"):
        bb = b[(b.test == test) & (b.stat == "busan_minus_other_sum")]
        add("3_busan_vs_other_weekly", f"③ 부산 − 그 외 (주간 지역 패널, {'전체' if test == 'H1' else '사건 창 밖'})",
            f"보조({test} 모형)", "기술 통계 (사전등록 가설 없음)",
            "; ".join(f"{r.attention} 차이 {r.coef:+.5f} (SE {r.se:.5f}, p {r.p_two_sided:.3f})" for r in bb.itertuples()))
    # 기업 쪽
    t47 = rd("T47_firm_sample_index")
    base = t47[t47.check.str.startswith("0_")]
    nn = rd("T44_nnews_all_firm")
    n5 = pd.concat([base[~base.attention.str.startswith("abn_news")].drop(columns=["check"]), nn.drop(columns=["check"])],
                   ignore_index=True)
    sets = [("5_news_n_news_all", "⑤ 뉴스 지표 n_news(전체), 기업", n5)]
    for ck, lab in [("7a_excl_dongwon_industries(holding)", "⑦a 동원산업(지주회사) 제외"),
                    ("7b_excl_dongwon_fb", "⑦b 동원F&B 제외"),
                    ("7c_all_firms_KOSPI_index", "⑦c 시장지수 전부 KOSPI (주 명세: 코스닥 상장사는 KOSDAQ)")]:
        sets.append((ck, lab, t47[t47.check == ck]))
    for ck, lab, t in sets:
        res = firm_v(t)
        for h in ("H2", "H3", "H5", "H6"):
            add(ck, lab, h, *res[h], key="H3_firm" if h == "H3" else None)
    # ⑥b 가짜 사건일
    p = rd("T46_placebo_pseudo_events")
    add("6b_placebo_pseudo_events", "⑥b 가짜 사건일 1,000개 대비 실제 CAR", "H2a·H5a (사건 CAR)",
        f"경험적 p<0.05 {int((p.p_empirical_two_sided < A).sum())}/4",
        "; ".join(f"{r.event} {r.window} CAR {r.actual_car:+.4f}, 가짜 분포 분위 {r.share_pseudo_le_actual:.3f}, 경험적 p {r.p_empirical_two_sided:.3f}"
                  for r in p.itertuples()))
    # ⑧ H3 기간별
    pr = rd("T48_H3_by_briefing_regime_price")
    for m in pr.model.unique():
        d = pr[pr.model == m]
        ok = ((d.inter_sum > 0) & (d.inter_p_holm < A) & (d.base_sum_S0 < 0)).any()
        add("8_H3_by_regime", f"⑧ H3 가격, {m}", "H3", "가격 부분 지지" if ok else "가격 부분 지지 안 됨",
            "; ".join(f"{r.attention} 상호작용합 {r.inter_sum:+.5f} (SE {r.inter_se:.5f}, Holm p {r.inter_p_holm:.3f}), S=0 누적 {r.base_sum_S0:+.5f}"
                      for r in d.itertuples()), key="H3_price")
    fr = rd("T48_H3_by_briefing_regime_firm")
    for m in fr.check.unique():
        d = fr[fr.check == m]
        ok = ((d.coef > 0) & (d.p_holm < A) & (d.base_b_S0 < 0)).any()
        add("8_H3_by_regime", f"⑧ H3 기업, {m}", "H3", "기업 부분 지지" if ok else "기업 부분 지지 안 됨",
            f"z×S 양(+)·Holm<0.05 {int(((d.coef > 0) & (d.p_holm < A)).sum())}개, 음(−)·Holm<0.05 {int(((d.coef < 0) & (d.p_holm < A)).sum())}개 "
            f"(신뢰 신호일 {int(d.n_signal_dates.iloc[0])}일, n {int(d.n.iloc[0])})", key="H3_firm")
    t49 = pd.DataFrame(rows)
    rc.save(t49, "T49_robust_summary")
    pd.set_option("display.width", 250, "display.max_colwidth", 160)
    print(t49[["check", "hypothesis", "implied_result", "preregistered_result", "same_as_preregistered"]].to_string(index=False))


if __name__ == "__main__":
    main()
