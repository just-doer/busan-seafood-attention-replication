"""06_confirm 판정표: 확인 단계 산출 폴더(config paths.confirm_out)의 T21–T31을 읽어 logs/deviations.md "사전등록 보완" 규칙대로 H1–H6을 판정한다.

산출: T32_verdicts.csv (같은 폴더). 실행: python -m src.06_confirm.verdicts (price·firm 뒤)
"""
from __future__ import annotations

import importlib

import pandas as pd

c = importlib.import_module("src.06_confirm.common")
A = c.C["alpha"]


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(c.OUT / f"{name}.csv")


def fmt(b, se=None, p=None) -> str:
    s = f"{b:+.5f}"
    if se is not None:
        s += f" (SE {se:.5f}"
        s += f", p {p:.3f})" if p is not None else ")"
    return s


def main() -> None:
    rows = []
    # H1
    t21 = rd("T21_H1_price_fe")
    h1 = t21[t21.stat == "sum_l0_l7"]
    ok = ((h1.coef < 0) & (h1.p_holm < A)).any()
    rows.append({"hypothesis": "H1", "verdict": "지지" if ok else "지지 안 됨",
                 "primary": "; ".join(f"{r.attention} 누적 {fmt(r.coef, r.se, r.p_holm)} Holm" for r in h1.itertuples()),
                 "rule": "누적 효과 < 0, Holm(2) p < 0.05 인 계열 ≥ 1"})
    # H2
    t25 = rd("T25_event_study_portfolio_CAR")
    t25["p_holm"] = c.holm(t25.p_portfolio.tolist())
    t28 = rd("T28_firm_attention_main")
    full = t28[t28["sample"] == "full"]
    t29 = rd("T29_firm_attention_x_share")
    co = t29[t29.share == "sh_coastal"]
    a1 = ((t25.car_portfolio < 0) & (t25.p_holm < A)).any()
    a2 = ((full.b < 0) & (full.p_holm < A)).any()
    b1 = ((co.d_interaction < 0) & (co.p_holm_coastal < A)).any()
    one = a1 or a2
    v = "지지" if (one and b1) else ("지지 안 됨 (부분: ①만)" if one else ("지지 안 됨 (부분: ②만)" if b1 else "지지 안 됨"))
    rows.append({"hypothesis": "H2", "verdict": v,
                 "primary": ("① 사건 CAR: " + "; ".join(f"{r.event} {r.window} {fmt(r.car_portfolio)} p {r.p_portfolio:.3f} (Holm {r.p_holm:.3f})"
                                                    for r in t25.itertuples())
                             + " | ① 관심 주효과 최소 Holm p " + f"{full.p_holm.min():.3f}"
                             + " | ② 관심×연근해양식: " + "; ".join(f"{r.attention} {fmt(r.d_interaction, r.se_interaction, r.p_holm_coastal)} Holm"
                                                              for r in co.itertuples())),
                 "rule": "① (사건 CAR<0 Holm(4) 또는 관심 주효과<0 Holm(6)) 그리고 ② 관심×sh_coastal<0 Holm(6)"})
    # H3
    t23 = rd("T23_H3_price_trust_interaction")
    pm = t23[t23.model == "H3_main"]
    p_ok = ((pm.inter_sum > 0) & (pm.inter_p_holm < A) & (pm.base_sum_S0 < 0)).any()
    t30 = rd("T30_H3_firm_trust_interaction")
    fm = t30[t30.signal.str.startswith("S ")]
    f_ok = ((fm.g_z_x_S > 0) & (fm.p_holm < A) & (fm.b_z_S0 < 0)).any()
    v = "지지" if (p_ok and f_ok) else ("지지 안 됨 (부분: 가격만)" if p_ok else ("지지 안 됨 (부분: 기업만)" if f_ok else "지지 안 됨"))
    rows.append({"hypothesis": "H3", "verdict": v,
                 "primary": ("가격: " + "; ".join(f"{r.attention} 상호작용합 {fmt(r.inter_sum, r.inter_se, r.inter_p_holm)} Holm, S=0 누적 {r.base_sum_S0:+.5f}"
                                                for r in pm.itertuples())
                             + f" | 기업: 최소 Holm p {fm.p_holm.min():.3f}; 신뢰 신호일 {int(pm.n_signal_dates.iloc[0])}일"),
                 "rule": "가격: 상호작용합>0 Holm(2), S=0 누적<0 / 기업: z×S>0 Holm(6), b<0 — 둘 다"})
    # H4
    t22 = rd("T22_H4_tost")
    pr = t22[t22.primary]
    if (pr.p_tost < A).all():
        v4 = "지지"
    elif pr.beyond_bound_at_5pct.any():
        v4 = "기각(효과 있음)"
    else:
        v4 = "지지 안 됨(정밀도 부족)"
    rows.append({"hypothesis": "H4", "verdict": v4,
                 "primary": "; ".join(f"{r.attention} 누적 {r.coef:+.5f} (SE {r.se:.5f}), 90% CI [{r.ci90_lo:+.5f}, {r.ci90_hi:+.5f}], "
                                      f"p_TOST {r.p_tost:.3f}, 최소 동등성 경계 {r.min_equiv_bound:.4f}"
                                      for r in pr.itertuples()),
                 "rule": "두 계열 모두 p_TOST<0.05 → 지지; 한 계열이라도 90% CI 전체가 ±0.005 밖 → 기각(효과 있음); 그 밖 → 지지 안 됨(정밀도 부족)"})
    # H5
    a_ok = (t25.p_portfolio < A).all()
    out = t28[t28["sample"] == "outside_event_windows"]
    b_ok = (out.p_holm >= A).all()
    v = "지지" if (a_ok and b_ok) else ("지지 안 됨 (부분: 사건 CAR만)" if a_ok else ("지지 안 됨 (부분: 창 밖 무관계만)" if b_ok else "지지 안 됨"))
    rows.append({"hypothesis": "H5", "verdict": v,
                 "primary": (f"사건 CAR p<0.05: {(t25.p_portfolio < A).sum()}/4 | 창 밖 관심 주효과 최소 Holm p {out.p_holm.min():.3f}"),
                 "rule": "CAR 4개 모두 p<0.05 그리고 창 밖 6개 모두 Holm p≥0.05"})
    # H6
    t31 = rd("T31_H6_attention_x_logassets")
    r = t31[t31.primary_H6].iloc[0]
    ok = (r.d_z_x_logassets > 0) and (r.p_cluster < A)
    rows.append({"hypothesis": "H6 (탐색적)", "verdict": "지지" if ok else "지지 안 됨",
                 "primary": f"abn_news_cum7×로그자산 {fmt(r.d_z_x_logassets, r.se, r.p_cluster)}, 순열 p {r.p_perm:.3f}",
                 "rule": "d > 0, 양측 p < 0.05"})
    t32 = pd.DataFrame(rows)
    c.save(t32, "T32_verdicts")
    pd.set_option("display.width", 250, "display.max_colwidth", 400)
    for r in t32.itertuples():
        print(f"{r.hypothesis}: {r.verdict}\n   {r.primary}")


if __name__ == "__main__":
    main()
