"""00_audit: 위판 가격 패널 점검 두 가지 (TASK_01-2 남은 항목, open_issues #15). 2019–2022만 쓴다.

1. 부산 지역(is_busan_region = 'Y') 거래 상위 20개 어종
   - 순위 기준: 2019–2022 위판금액 합 (원). 중량 합·거래 행 수·거래일 수·kg당 평균 단가(금액 합/중량 합)를 함께 적는다.
2. 일별 결측 비율 — 패널은 거래가 있는 (날짜, 위판장, 어종)만 행으로 가지므로 '결측' = 그날 거래 행이 없음.
   분모 두 가지:
   - 달력일: 2019-01-01~2022-12-31 1,461일
   - 개장일: 해당 범위(전국 또는 부산 지역, 위판장)에서 어떤 어종이든 거래가 있었던 날
   (a) 전체: 전국·부산 지역에서 거래가 없는 날의 비율
   (b) 부산 상위 20개 어종: 부산 지역 합산·전국 합산 기준 결측 비율
   (c) 위판장 × 어종 칸 전체 분포: 칸마다 (그 위판장 개장일 중 그 어종 거래가 없는 날 비율)의 분위수
   (d) 부산 지역 위판장별 개장일 수와 달력일 대비 결측 비율

확인 표본 잠금: panel_price.parquet에서 sample == 'discovery' 행만 읽는다 (2023 이후 행은 읽지 않음).
산출: data/interim/wipan_busan_top20_2019_2022.csv, data/interim/wipan_missing_2019_2022.csv,
      data/interim/wipan_missing_cells_2019_2022.csv
실행: python -m src.00_audit.wipan_coverage
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from src.common import path, split_date

COLS = ["date", "market_code", "species_code", "sample", "market_name", "union_name", "is_busan_region",
        "species_name", "kg_total", "sales_total", "n_tx_total"]


def load_discovery() -> pd.DataFrame:
    t = pq.read_table(path("final") / "panel_price.parquet", columns=COLS,
                      filters=[("sample", "==", "discovery")])
    df = t.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    assert df.date.max() < split_date(), "2023 이후 행이 섞였다"
    return df


def miss(days_with: int, denom: int) -> float:
    return round(1 - days_with / denom, 4) if denom else float("nan")


def main() -> None:
    df = load_discovery()
    cal = pd.date_range("2019-01-01", split_date() - pd.Timedelta(days=1), freq="D")
    n_cal = len(cal)
    bs = df[df.is_busan_region == "Y"]
    open_nat = df.date.nunique()
    open_bs = bs.date.nunique()
    print(f"2019–2022 행 {len(df):,} (부산 지역 {len(bs):,}), 달력일 {n_cal}")
    print(f"(a) 거래 있는 날: 전국 {open_nat} (결측 {miss(open_nat, n_cal):.2%}), "
          f"부산 지역 {open_bs} (결측 {miss(open_bs, n_cal):.2%})")

    # 1. 부산 상위 20개 어종
    g = bs.groupby(["species_code", "species_name"]).agg(
        sales_krw=("sales_total", "sum"), kg=("kg_total", "sum"), n_tx=("n_tx_total", "sum"),
        days=("date", "nunique"), n_markets=("market_code", "nunique")).reset_index()
    g = g.sort_values("sales_krw", ascending=False).reset_index(drop=True)
    g["share_sales"] = (g.sales_krw / g.sales_krw.sum()).round(4)
    g["cum_share_sales"] = g.share_sales.cumsum().round(4)
    g["price_kg"] = (g.sales_krw / g.kg).round(0)
    g["rank_sales"] = g.index + 1
    g["rank_kg"] = g.kg.rank(ascending=False, method="min").astype(int)
    top = g.head(20).copy()

    # 2(b). 상위 20개 어종 결측 비율 (부산 지역 합산, 전국 합산)
    nat_days = df[df.species_code.isin(top.species_code)].groupby("species_code").date.nunique()
    top["miss_busan_cal"] = top.days.map(lambda d: miss(d, n_cal))
    top["miss_busan_open"] = top.days.map(lambda d: miss(d, open_bs))
    top["days_national"] = top.species_code.map(nat_days)
    top["miss_nat_cal"] = top.days_national.map(lambda d: miss(d, n_cal))
    top["miss_nat_open"] = top.days_national.map(lambda d: miss(d, open_nat))
    out = path("interim")
    top.to_csv(out / "wipan_busan_top20_2019_2022.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print("\n1. 부산 지역 상위 20개 어종 (위판금액 합 기준, 2019–2022)")
    show = top[["rank_sales", "species_code", "species_name", "sales_krw", "share_sales", "cum_share_sales",
                "kg", "rank_kg", "price_kg", "days", "n_markets"]].copy()
    show["sales_krw"] = (show.sales_krw / 1e8).round(1)  # 억원
    show["kg"] = (show.kg / 1e3).round(0)  # 톤
    print(show.rename(columns={"sales_krw": "sales_억원", "kg": "ton"}).to_string(index=False))

    print("\n2(b). 상위 20개 어종 일별 결측 비율 (부산 지역 합산 / 전국 합산; 분모 달력일·개장일)")
    print(top[["rank_sales", "species_name", "days", "miss_busan_cal", "miss_busan_open", "days_national",
               "miss_nat_cal", "miss_nat_open"]].to_string(index=False))

    # 2(c). 위판장 × 어종 칸 분포
    mk_open = df.groupby("market_code").date.nunique().rename("market_open_days")
    cells = df.groupby(["market_code", "species_code"]).date.nunique().rename("days").reset_index()
    cells = cells.join(mk_open, on="market_code")
    cells["miss_open"] = 1 - cells.days / cells.market_open_days
    cells["miss_cal"] = 1 - cells.days / n_cal
    cells["is_busan_region"] = cells.market_code.map(df.drop_duplicates("market_code")
                                                     .set_index("market_code").is_busan_region)
    cells.to_csv(out / "wipan_missing_cells_2019_2022.csv", index=False, encoding="utf-8-sig")
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    rows = []
    for lab, c in [("전국", cells), ("부산 지역", cells[cells.is_busan_region == "Y"])]:
        for col, den in [("miss_open", "위판장 개장일"), ("miss_cal", "달력일")]:
            r = {"범위": lab, "분모": den, "칸 수": len(c)}
            r.update({f"p{int(x * 100)}": round(c[col].quantile(x), 3) for x in q})
            r["결측<50% 칸"] = int((c[col] < 0.5).sum())
            r["결측<20% 칸"] = int((c[col] < 0.2).sum())
            rows.append(r)
    dist = pd.DataFrame(rows)
    print("\n2(c). 위판장×어종 칸별 결측 비율 분포")
    print(dist.to_string(index=False))

    # 2(d). 부산 지역 위판장별
    bm = bs.groupby(["market_code", "market_name", "union_name"]).agg(
        open_days=("date", "nunique"), n_species=("species_code", "nunique"),
        sales_krw=("sales_total", "sum")).reset_index()
    bm["miss_cal"] = bm.open_days.map(lambda d: miss(d, n_cal))
    bm["sales_억원"] = (bm.pop("sales_krw") / 1e8).round(1)
    print("\n2(d). 부산 지역 위판장별 개장일 (달력일 대비 결측)")
    print(bm.sort_values("market_code").to_string(index=False))

    summ = pd.concat([
        pd.DataFrame([{"항목": "전국 거래 있는 날", "값": open_nat, "결측_달력일": miss(open_nat, n_cal)},
                      {"항목": "부산 지역 거래 있는 날", "값": open_bs, "결측_달력일": miss(open_bs, n_cal)}]),
        dist.assign(항목="칸 분포"),
        bm.assign(항목="부산 위판장"),
    ], ignore_index=True)
    summ.to_csv(out / "wipan_missing_2019_2022.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
