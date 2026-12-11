"""00_audit: 어종상태코드 점검 (2019–2022 파일만 연다).

1. 일별(15102791)·집계(15102794) 각각 어종상태코드 × 어종상태명 교차표 (행 수, 금액 비중)
2. 두 파일을 날짜 × 위판장 × 어종 × 어종상태코드로 맞춰, 어종상태 없이 맞출 때와 비교
   — 어종상태코드가 두 파일에서 다르게 붙은 거래 규모를 본다.
실행: python -m src.00_audit.wipan_state_check
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from src.common import split_date

wr = importlib.import_module("src.02_build.wipan_read")
pp = importlib.import_module("src.02_build.panel_price")

D = {"위판일자": "date", "위판장코드": "market_code", "수산물표준코드": "species_code",
     "어종상태코드": "state_code", "어종상태명": "state_name", "위판중량": "kg", "위판금액": "sales"}
A = {"위판일자": "date", "위판장코드": "market_code", "수산물표준코드": "species_code",
     "어종상태코드": "state_code", "어종상태명": "state_name", "물량(킬로그램)": "kg", "총 판매액": "sales"}
K = ["date", "market_code", "species_code", "state_code"]


def load(pk: str, cols: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = str(split_date().date())
    last = (split_date() - pd.Timedelta(days=1)).strftime("%Y%m%d")
    keys, xt = [], []
    for src, month, df in wr.iter_months(pk, list(cols), until=last):
        df = df.rename(columns=cols)
        df = df[(df.date >= "2019-01-01") & (df.date < split)]
        df["kg"], df["sales"] = pp._num(df["kg"]), pp._num(df["sales"])
        df = df[df[["kg", "sales"]].notna().all(axis=1)]
        xt.append(df.groupby(["state_code", "state_name"]).agg(rows=("kg", "size"), sales=("sales", "sum")))
        keys.append(df.groupby(K)[["kg", "sales"]].sum())
    x = pd.concat(xt).groupby(level=[0, 1]).sum()
    k = pd.concat(keys).groupby(level=list(range(len(K)))).sum().reset_index()
    return x, k


def show_xt(lab: str, x: pd.DataFrame) -> None:
    x = x.copy()
    x["sales_share_in_code"] = (x.sales / x.groupby(level=0).sales.transform("sum")).round(4)
    x["rows_share_in_code"] = (x.rows / x.groupby(level=0).rows.transform("sum")).round(4)
    print(f"\n== {lab}: 어종상태코드 × 어종상태명 (2019–2022)")
    print(x[["rows", "rows_share_in_code", "sales_share_in_code"]].to_string())


def main() -> None:
    xd, kd = load("15102791", D)
    xa, ka = load("15102794", A)
    show_xt("일별 15102791", xd)
    show_xt("집계 15102794", xa)

    j = kd.merge(ka, on=K, how="outer", suffixes=("_d", "_a"), indicator=True)
    both = j[j._merge == "both"]
    eq = np.isclose(both.sales_d, both.sales_a) & np.isclose(both.kg_d, both.kg_a)
    print(f"\n== 날짜×위판장×어종×어종상태 맞춤: 양쪽 {len(both):,} (값 같음 {eq.mean():.6f}), "
          f"일별만 {int((j._merge == 'left_only').sum()):,}, 집계만 {int((j._merge == 'right_only').sum()):,}")
    tot = kd.sales.sum()
    print(f"  일별만 키 금액 비중 {j[j._merge == 'left_only'].sales_d.sum() / tot:.4f}, "
          f"값 다른 키 금액 비중(일별 기준) {both[~eq].sales_d.sum() / tot:.4f}")

    # 어종상태가 다르게 붙은 경우: 날짜×위판장×어종에서 어느 코드끼리 엇갈리는지
    K3 = K[:3]
    d3 = kd.pivot_table(index=K3, columns="state_code", values="sales", aggfunc="sum").fillna(0)
    a3 = ka.pivot_table(index=K3, columns="state_code", values="sales", aggfunc="sum").fillna(0)
    cols = sorted(set(d3.columns) | set(a3.columns))
    d3, a3 = d3.reindex(columns=cols, fill_value=0), a3.reindex(columns=cols, fill_value=0)
    idx = d3.index.intersection(a3.index)
    d3, a3 = d3.loc[idx], a3.loc[idx]
    same_total = np.isclose(d3.sum(axis=1), a3.sum(axis=1))
    diff = ~np.isclose(d3, a3).all(axis=1) & same_total
    print(f"  날짜×위판장×어종 {len(idx):,}개 중 합계는 같은데 어종상태별 배분이 다른 칸 {int(diff.sum()):,} "
          f"(금액 비중 {d3[diff].sum(axis=1).sum() / tot:.4f})")
    # 엇갈림 방향: 일별 코드별 금액 vs 집계 코드별 금액 (배분이 다른 칸만)
    print("  배분이 다른 칸의 어종상태별 금액 합 (억원): 일별 / 집계")
    print(pd.DataFrame({"daily": (d3[diff].sum() / 1e8).round(1), "agg": (a3[diff].sum() / 1e8).round(1)}).to_string())


if __name__ == "__main__":
    main()
