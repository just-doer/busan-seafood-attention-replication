"""R1. 효과 크기 단위 환산 (사후 탐색 분석).

1) 확인기간(2023–2025) 비정상 검색·뉴스 관심의 SD, IQR, 1/5/95/99 분위수: 사건 창(2023-07-04, 2023-08-24 각 ±7일) 밖 날짜와 전체.
2) H4 주모형(06 price.py와 같은 모형, 사건 창 밖)의 Σβ와 90% CI를 세 단위로 환산:
   (a) 발견기간 1 SD (기존 보고 단위), (b) 확인기간 사건 창 밖 1 SD, (c) 확인기간 사건 창 밖 IQR.
   관심 변수는 원래 값/발견 SD로 들어가므로 1 원단위당 효과 = Σβ/SD_disc. (b) = Σβ·SD_conf_out/SD_disc, (c) = Σβ·IQR/SD_disc.
3) 비정상 관심을 1/99, 5/95 분위에서 윈저라이즈한 뒤 H4 주모형을 다시 추정. 분위수는 확인기간(2023–2025) 일별 값에서 구해
   2019–2025 계열 전체에 적용한다 (확인기간 첫 7일의 시차가 2022년 말 값을 쓰므로). 척도는 기존대로 발견 SD.
산출: results/revision/R1a_attention_dispersion.csv, R1b_H4_units.csv, R1c_H4_winsor.csv
실행: python -m src.09_revision.r1_effect_units
"""
from __future__ import annotations

import importlib

import pandas as pd

from src.common import split_date

rv = importlib.import_module("src.09_revision.common")
c = rv.c


def dispersion(a: pd.DataFrame) -> pd.DataFrame:
    conf = a[a.date >= split_date()].reset_index(drop=True)
    out_mask = ~c.in_event_window(conf.date)
    rows = []
    for scope, d in [("confirm_outside_event_windows", conf[out_mask]), ("confirm_all", conf)]:
        for v in c.ATT:
            s = d[v].dropna()
            q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            rows.append({"scope": scope, "attention": v, "n_days": int(len(s)), "sd": s.std(), "iqr": q[0.75] - q[0.25],
                         "p01": q[0.01], "p05": q[0.05], "p25": q[0.25], "median": q[0.5], "p75": q[0.75],
                         "p95": q[0.95], "p99": q[0.99], "min": s.min(), "max": s.max()})
    return pd.DataFrame(rows)


def main() -> None:
    a, sd = c.attention_both()
    disp = dispersion(a)
    disp["sd_discovery"] = disp.attention.map(sd)
    disp["sd_ratio_to_discovery"] = disp.sd / disp.sd_discovery
    disp["iqr_ratio_to_discovery_sd"] = disp.iqr / disp.sd_discovery
    f1 = rv.save(disp, "R1a_attention_dispersion")

    x = rv.price_x(a, sd)
    base = pd.DataFrame(rv.h4_rows(x, "H4_main_reestimated"))
    out = disp[disp.scope == "confirm_outside_event_windows"].set_index("attention")
    rows = []
    for _, r in base.iterrows():
        v = r.attention
        for unit, mult in [("(a) discovery 1 SD (reported)", 1.0),
                           ("(b) confirm outside-window 1 SD", out.loc[v, "sd"] / sd[v]),
                           ("(c) confirm outside-window IQR", out.loc[v, "iqr"] / sd[v])]:
            rows.append({"attention": v, "unit": unit, "multiplier_vs_discovery_sd": mult,
                         "sum_beta": r.sum_beta * mult, "ci90_lo": r.ci90_lo * mult, "ci90_hi": r.ci90_hi * mult,
                         "ci90_within_0.005": (r.ci90_lo * mult > -rv.BOUND) and (r.ci90_hi * mult < rv.BOUND),
                         "n_obs": r.n_obs})
    units = pd.DataFrame(rows)
    f2 = rv.save(units, "R1b_H4_units")

    conf = a[a.date >= split_date()]
    wrows = list(base.assign(model="no winsorizing (main)").to_dict("records"))
    for lo, hi in [(0.01, 0.99), (0.05, 0.95)]:
        aw = a.copy()
        for v in c.ATT:
            ql, qh = conf[v].quantile([lo, hi])
            aw[v] = aw[v].clip(ql, qh)
        wrows += rv.h4_rows(rv.price_x(aw, sd), f"winsorized {int(lo*100)}/{int(hi*100)} (confirm-period quantiles)")
    wins = pd.DataFrame(wrows)
    f3 = rv.save(wins, "R1c_H4_winsor")

    pd.set_option("display.width", 220)
    print(disp.to_string(index=False))
    print(units.to_string(index=False))
    print(wins[["model", "attention", "sum_beta", "ci90_lo", "ci90_hi", "p_tost", "tost_pass_0.005", "min_equiv_bound", "n_obs"]].to_string(index=False))
    print("saved:", f1, f2, f3)


if __name__ == "__main__":
    main()
