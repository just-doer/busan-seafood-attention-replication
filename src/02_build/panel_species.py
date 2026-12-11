"""02_build: 어종 단위 분석 패널 (2026-12-10 연구자 결정, config.yaml `analysis_unit`).

1. 주 분석 패널  data/final/panel_species_daily.parquet
   키: date × species_code × state_code (전국 합산). 거래가 있는 날만 행이 있다.
2. 부산 비교 패널  data/final/panel_species_weekly_region.parquet
   키: week_start × sample × species_code × state_code × is_busan_region.
   주는 월요일 시작. 2022-12-26 주는 2022-12-31까지(discovery)와 2023-01-01(confirm)로 나뉘므로 sample을 키에 넣는다.
3. 강건성용 합산 패널  data/final/panel_species_daily_pooled.parquet (2026-12-10 연구자 결정, open_issues #17)
   키: date × species_code (어종상태를 합친 전국 합산). n_main_set_states = 그 어종의 main_set=Y 어종상태 수
   (기존 2019–2022 판정을 그대로 옮긴 값, 새 판정 아님).
4. 단가 = 위판금액 합 ÷ 위판중량(kg) 합 (집계 파일 열 이름으로는 총 판매액 ÷ 물량(킬로그램)). 두 합이 모두 0보다 클 때만.
   '거래 있는 날' = 단가가 정의되는 날 (중량 합 > 0, 금액 합 > 0).
5. main_set: 2019–2022 달력일(1,461일) 중 거래 없는 날 비율 ≤ analysis_unit.main_set_max_missing 인
   어종×어종상태 → 'Y', 나머지 'N'. 판정은 2019–2022 행으로만 한다. 2019–2022에 거래가 없는 조합은 'N'.

어종상태 코드: 일별 파일(15102791)의 어종상태코드를 그대로 쓴다 (2026-12-10 연구자 확정, open_issues #17).
  집계 파일(15102794)은 대조용으로만 쓴다.
원천: 일자별 위탁판매현황 15102791. 거래 행 정리는 panel_price와 같은 src/02_build/wipan_tx.py
  (숫자 아닌 중량·금액 행, 빈 어종코드 행, 중량·금액 ≤ 0 행(#18) 제외; 단계별 행 수는 data/interim/panel_species_build_log.csv).
is_busan_region: panel_price.py와 같은 산지조합코드 규칙 (374·355 → Y), 거래 행의 산지조합코드로 판정.
코드표 (Codex 리뷰 H1): species_name·state_name은 2019–2022 행으로만 만든다. 2023 이후에만 나오는 어종·어종상태
  코드는 이름을 비우고 data/interim/confirm_new_codes_species.csv 로 뺀다 (내용은 출력하지 않음).
대조 (2019–2022만): ① panel_price.parquet 중량·금액 합계 ② 집계 파일 15102794를 날짜×어종×어종상태로 합산한 값.

확인 표본 잠금: 2023 이후 행은 저장하되 행 수와 키 중복만 확인한다.
실행: python -m src.02_build.panel_species
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common import load_config, path, split_date

wr = importlib.import_module("src.02_build.wipan_read")
tx = importlib.import_module("src.02_build.wipan_tx")

DAILY, AGG = "15102791", "15102794"
COLS = {"위판일자": "date", "산지조합코드": "union_code", "위판장코드": "market_code",
        "수산물표준코드": "species_code", "수산물표준코드명": "species_name",
        "어종상태코드": "state_code", "어종상태명": "state_name", "위판중량": "kg", "위판금액": "sales"}
AGG_COLS = {"위판일자": "date", "수산물표준코드": "species_code", "어종상태코드": "state_code",
            "물량(킬로그램)": "kg", "총 판매액": "sales"}
SK = ["species_code", "state_code"]
D_KEY = ["date"] + SK
P_KEY = ["date", "species_code"]
W_KEY = ["week_start", "sample"] + SK + ["is_busan_region"]


NAME_COLS = [("species_code", "species_name"), ("state_code", "state_name")]


def read_market_level() -> tuple[pd.DataFrame, dict, list[dict]]:
    """날짜 × 어종 × 어종상태 × 위판장 × 지역 합산, (코드, 이름, disc) 행 수, 빌드 로그."""
    cfg = load_config()["period"]
    split = split_date()
    parts, log = [], []
    names = {c: [] for c, _ in NAME_COLS}
    for src, month, df in wr.iter_months(DAILY, list(COLS)):
        df = df.rename(columns=COLS)
        df, st, _ = tx.clean(df, cfg["start"], cfg["end"], split)
        df["is_busan_region"] = np.where(df.union_code.isin(list(tx.BUSAN_UNION)), "Y", "N")
        for c, n in NAME_COLS:
            names[c].append(tx.name_rows(df, c, n, split))
        g = df.groupby(D_KEY + ["market_code", "is_busan_region"], sort=False).agg(
            kg=("kg", "sum"), sales=("sales", "sum"), n_tx=("kg", "size")).reset_index()
        parts.append(g)
        st.update({"src": src, "month": month, "rows_key_market_region": len(g)})
        log.append(st)
        print(f"  {month}: 집계 {len(g):,}", flush=True)
    m = pd.concat(parts, ignore_index=True)
    m = m.groupby(D_KEY + ["market_code", "is_busan_region"], sort=False)[["kg", "sales", "n_tx"]].sum().reset_index()
    nm = {c: tx.collapse_names(names[c], c, n) for c, n in NAME_COLS}
    return m, nm, log


def _names(nm: dict) -> list[tuple[str, pd.Series]]:
    """2019–2022 코드표 (Codex 리뷰 H1).
    - species_name: 2019–2022 이름 (여럿이면 '|')
    - state_name: 2019–2022 일별 파일에서 그 코드에 가장 많이 붙은 어종상태명 (행 수 기준).
      일별 파일은 같은 코드에 여러 이름이 붙어 있다 (open_issues #17).
    2019–2022 코드표에 없는 코드는 빈 값 (confirm_new_codes_species.csv 참고)."""
    sp = tx.codebook(nm["species_code"], "species_code", "species_name").species_name
    st = tx.codebook(nm["state_code"], "state_code", "state_name").state_name_mode.rename("state_name")
    return [("species_code", sp), ("state_code", st)]


def _price(df: pd.DataFrame) -> pd.Series:
    return (df.sales / df.kg).where((df.kg > 0) & (df.sales > 0))


def add_names(df: pd.DataFrame, nm) -> pd.DataFrame:
    for code, s in nm:
        df = df.join(s, on=code)
    return df


def main() -> None:
    cfg = load_config()["analysis_unit"]
    split = split_date()
    print("일별 위판 파일 읽기:")
    m, names, log = read_market_level()
    nm = _names(names)
    newc = pd.concat([tx.new_codes(names[c], c, n, c) for c, n in NAME_COLS], ignore_index=True)
    newc.to_csv(path("interim") / "confirm_new_codes_species.csv", index=False, encoding="utf-8-sig")
    lg = pd.DataFrame(log)
    lg[["src", "month"] + [c for c in lg.columns if c not in ("src", "month")]].to_csv(
        path("interim") / "panel_species_build_log.csv", index=False, encoding="utf-8-sig")

    # 1. 일 × 어종 × 어종상태, 전국 합산
    d = m.groupby(D_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), n_tx=("n_tx", "sum"),
                             n_markets=("market_code", "nunique")).reset_index()
    d["price_kg"] = _price(d)
    d["sample"] = np.where(d.date < split, "discovery", "confirm")

    # 2. main_set 판정 (2019–2022만)
    disc = d[(d["sample"] == "discovery") & d.price_kg.notna()]
    n_cal = len(pd.date_range(load_config()["period"]["start"], split - pd.Timedelta(days=1), freq="D"))
    sel = disc.groupby(SK).agg(trade_days_disc=("date", "nunique"), sales_disc=("sales", "sum")).reset_index()
    sel["miss_rate_disc"] = 1 - sel.trade_days_disc / n_cal
    sel["main_set"] = np.where(sel.miss_rate_disc <= cfg["main_set_max_missing"], "Y", "N")
    d = d.merge(sel[SK + ["trade_days_disc", "miss_rate_disc", "main_set"]], on=SK, how="left", validate="many_to_one")
    d["main_set"] = d.main_set.fillna("N")
    d = add_names(d, nm)
    first = D_KEY + ["sample", "species_name", "state_name", "main_set"]
    d = d[first + [c for c in d.columns if c not in first]].sort_values(D_KEY).reset_index(drop=True)

    # 3. 주 × 어종 × 어종상태 × 지역
    m["sample"] = np.where(m.date < split, "discovery", "confirm")
    m["week_start"] = m.date - pd.to_timedelta(m.date.dt.weekday, unit="D")  # 월요일
    assert cfg["week_start"] == "MON"
    w = m.groupby(W_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), n_tx=("n_tx", "sum"),
                             n_days=("date", "nunique"), n_markets=("market_code", "nunique")).reset_index()
    w["price_kg"] = _price(w)
    w = w.merge(sel[SK + ["main_set"]], on=SK, how="left", validate="many_to_one")
    w["main_set"] = w.main_set.fillna("N")
    w = add_names(w, nm)
    firstw = W_KEY + ["species_name", "state_name", "main_set"]
    w = w[firstw + [c for c in w.columns if c not in firstw]].sort_values(W_KEY).reset_index(drop=True)

    # 4. 일 × 어종 (어종상태 합산, 강건성용)
    nms = sel[sel.main_set == "Y"].groupby("species_code").size().rename("n_main_set_states")
    pm = m.groupby(P_KEY).agg(n_markets=("market_code", "nunique"))
    p = d.groupby(P_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), n_tx=("n_tx", "sum"),
                             n_states=("state_code", "nunique")).join(pm).reset_index()
    p["price_kg"] = _price(p)
    p["sample"] = np.where(p.date < split, "discovery", "confirm")
    p = p.join(nms, on="species_code")
    p["n_main_set_states"] = p.n_main_set_states.fillna(0).astype(int)
    p = p.join(nm[0][1], on="species_code")
    firstp = P_KEY + ["sample", "species_name", "n_main_set_states"]
    p = p[firstp + [c for c in p.columns if c not in firstp]].sort_values(P_KEY).reset_index(drop=True)

    dup_d, dup_w, dup_p = (int(d.duplicated(D_KEY).sum()), int(w.duplicated(W_KEY).sum()),
                           int(p.duplicated(P_KEY).sum()))
    assert dup_d == 0 and dup_w == 0 and dup_p == 0, (dup_d, dup_w, dup_p)
    assert len(p) == len(d[P_KEY].drop_duplicates())
    # 저장 전 빈 키 검사: 키 열에 결측이나 빈 문자열(공백만 있는 값 포함)이 있으면 멈춘다
    for lab, df, key in [("daily", d, D_KEY), ("weekly_region", w, W_KEY), ("pooled", p, P_KEY)]:
        n_na = int(df[key].isna().any(axis=1).sum())
        strk = [c for c in key if not pd.api.types.is_datetime64_any_dtype(df[c])]  # 날짜 밖 키 열 전부
        n_empty = int(df[strk].apply(lambda c: c.astype(str).str.strip() == "").any(axis=1).sum())
        assert n_na == 0 and n_empty == 0, f"{lab}: 키 결측 {n_na}, 빈 키 {n_empty}"
    out = path("final")
    d.to_parquet(out / "panel_species_daily.parquet", index=False)
    w.to_parquet(out / "panel_species_weekly_region.parquet", index=False)
    p.to_parquet(out / "panel_species_daily_pooled.parquet", index=False)
    # 선정 목록과 화면 출력에는 2019–2022 이름만 쓴다 (확인 표본 잠금)
    sel_out = add_names(sel.copy(), nm).sort_values(["main_set", "sales_disc"], ascending=[False, False])
    sel_out.to_csv(path("interim") / "species_state_main_set_2019_2022.csv", index=False, encoding="utf-8-sig")

    # 보고: 2023 이후는 행 수·키 중복만
    for lab, df, key in [("panel_species_daily", d, D_KEY), ("panel_species_weekly_region", w, W_KEY),
                         ("panel_species_daily_pooled", p, P_KEY)]:
        n_disc = int((df["sample"] == "discovery").sum())
        print(f"\n{lab}: 행 {len(df):,} (2019–2022 {n_disc:,} / 2023~ {len(df) - n_disc:,}), 키 중복 0")

    dn = {c: names[c][names[c].disc] for c, _ in NAME_COLS}
    s = lg.sum(numeric_only=True)
    print("\n거래 행 수 (2019–2022 / 2023~): "
          f"기간 안 {int(s.rows_in_period_disc):,} / {int(s.rows_in_period_conf):,} · "
          f"숫자 오류 제외 {int(s.rows_bad_num_disc)} / {int(s.rows_bad_num_conf)} · "
          f"빈 어종코드 제외 {int(s.rows_empty_species_disc)} / {int(s.rows_empty_species_conf)} · "
          f"중량·금액 ≤ 0 제외 {int(s.rows_nonpos_disc)} / {int(s.rows_nonpos_conf)} · "
          f"남은 행 {int(s.rows_kept_disc):,} / {int(s.rows_kept_conf):,}")
    print(f"2023 이후 새 코드 목록 confirm_new_codes_species.csv: {len(newc)}행 (내용은 출력하지 않음)")
    print(f"[2019–2022] 어종상태 코드별 최빈 이름: {nm[1][1].sort_index().to_dict()} (교차표: python -m src.00_audit.wipan_state_check)")
    print(f"[2019–2022] 이름이 여러 개인 코드: 어종 {int((dn['species_code'].groupby('species_code').species_name.nunique() > 1).sum())}, "
          f"어종상태 {int((dn['state_code'].groupby('state_code').state_name.nunique() > 1).sum())}")
    dd = d[d["sample"] == "discovery"]
    print(f"[2019–2022] 어종×어종상태 조합 {len(sel):,} (거래 있는 날이 하루 이상), "
          f"중량>0·금액≤0 이라 단가 없는 행 {int(((dd.kg > 0) & (dd.sales <= 0)).sum())}, "
          f"중량≤0 행 {int((dd.kg <= 0).sum())}")

    # 대조 ① panel_price 합계
    ppd = pq.read_table(path("final") / "panel_price.parquet", columns=["kg_total", "sales_total"],
                        filters=[("sample", "==", "discovery")]).to_pandas()
    print(f"[2019–2022] panel_price 대조: 중량 합 비 {dd.kg.sum() / ppd.kg_total.sum():.10f}, "
          f"금액 합 비 {dd.sales.sum() / ppd.sales_total.sum():.10f}")
    pdd = p[p["sample"] == "discovery"]
    print(f"[2019–2022] 합산 패널 대조: 중량 합 비 {pdd.kg.sum() / dd.kg.sum():.10f}, 금액 합 비 {pdd.sales.sum() / dd.sales.sum():.10f}, "
          f"어종 {pdd.species_code.nunique()}, 어종상태가 둘 이상인 행 비율 {(pdd.n_states > 1).mean():.4f}, "
          f"단가 없는 행 {int(pdd.price_kg.isna().sum())}, main_set=Y 어종상태가 있는 어종 {int((pdd.drop_duplicates('species_code').n_main_set_states > 0).sum())}")
    wd = w[w["sample"] == "discovery"]
    print(f"[2019–2022] 주간 패널 대조: 중량 합 비 {wd.kg.sum() / dd.kg.sum():.10f}, 금액 합 비 {wd.sales.sum() / dd.sales.sum():.10f}")

    # 대조 ② 집계 파일 (2019–2022 파일만 연다)
    last = (split - pd.Timedelta(days=1)).strftime("%Y%m%d")
    ag = []
    for src, month, a in wr.iter_months(AGG, list(AGG_COLS), until=last):
        a = a.rename(columns=AGG_COLS)
        a["date"] = pd.to_datetime(a["date"], format="%Y-%m-%d")
        a = a[(a.date >= pd.Timestamp(load_config()["period"]["start"])) & (a.date < split)]
        a["kg"], a["sales"] = tx.num(a["kg"]), tx.num(a["sales"])
        a["bad"] = a[["kg", "sales"]].isna().any(axis=1)
        ag.append(a.groupby(D_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), bad=("bad", "any")).reset_index())
    ag = pd.concat(ag).groupby(D_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), bad=("bad", "any")).reset_index()
    ag.loc[ag.bad, ["kg", "sales"]] = np.nan  # 파싱 실패 키는 결측 (Codex 리뷰 L4)
    j = dd[D_KEY + ["kg", "sales"]].merge(ag, on=D_KEY, how="outer", suffixes=("", "_agg"), indicator=True, validate="one_to_one")
    both = j[j._merge == "both"]
    n_fail = int(both.bad.astype(bool).sum())
    both = both[~both.bad.astype(bool)]
    print(f"[2019–2022] 집계 파일 대조 (날짜×어종×어종상태): 키 양쪽 {len(both) + n_fail:,} (집계 파싱 실패 {n_fail}), "
          f"일별만 {int((j._merge == 'left_only').sum())}, "
          f"집계만 {int((j._merge == 'right_only').sum())}, 중량 같은 비율 {np.isclose(both.kg, both.kg_agg).mean():.6f}, "
          f"금액 같은 비율 {np.isclose(both.sales, both.sales_agg).mean():.6f}")
    # 합산 패널(date × species_code)도 집계 파일과 대조: 어종상태 배분 차이(#17)가 사라지는지
    agp = ag.groupby(P_KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), bad=("bad", "any")).reset_index()
    agp.loc[agp.bad, ["kg", "sales"]] = np.nan
    jp = pdd[P_KEY + ["kg", "sales"]].merge(agp, on=P_KEY, how="outer", suffixes=("", "_agg"), indicator=True,
                                            validate="one_to_one")
    bp = jp[jp._merge == "both"]
    fp = int(bp.bad.astype(bool).sum())
    bp = bp[~bp.bad.astype(bool)]
    print(f"[2019–2022] 집계 파일 대조 (합산 패널, 날짜×어종): 키 양쪽 {len(bp) + fp:,} (집계 파싱 실패 {fp}), "
          f"일별만 {int((jp._merge == 'left_only').sum())}, 집계만 {int((jp._merge == 'right_only').sum())}, "
          f"중량 같은 비율 {np.isclose(bp.kg, bp.kg_agg).mean():.6f}, 금액 같은 비율 {np.isclose(bp.sales, bp.sales_agg).mean():.6f}")

    y = sel_out[sel_out.main_set == "Y"].copy()
    y["sales_억원"] = (y.pop("sales_disc") / 1e8).round(1)
    y["miss_rate_disc"] = y.miss_rate_disc.round(4)
    pd.set_option("display.width", 250)
    print(f"\nmain_set=Y (2019–2022 거래 없는 날 ≤ {cfg['main_set_max_missing']:.0%}): {len(y)}개 / 전체 {len(sel)}개")
    print(y[["species_code", "species_name", "state_code", "state_name", "trade_days_disc", "miss_rate_disc",
             "sales_억원"]].to_string(index=False))
    print(f"main_set=Y 금액 비중 (2019–2022): {sel[sel.main_set == 'Y'].sales_disc.sum() / sel.sales_disc.sum():.4f}")


if __name__ == "__main__":
    main()
