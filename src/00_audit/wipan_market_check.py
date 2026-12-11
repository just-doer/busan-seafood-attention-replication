"""00_audit: 위판 자료 두 개(15102791 일별, 15102794 집계)에 부산공동어시장이 있는지 확인.

2019–2022 행의 위판장명·산지조합명만 본다 (확인 표본 잠금: 2023 이후 행은 이름도 보지 않는다).
찾는 말: 공동어시장, 공동, 어시장, 선망, 저인망, 기선, 정치망, 부산
실행: python -m src.00_audit.wipan_market_check
"""
from __future__ import annotations

import importlib

import pandas as pd

from src.common import split_date

wr = importlib.import_module("src.02_build.wipan_read")
COLS = {"위판일자": "date", "위판장코드": "market_code", "위판장명": "market_name",
        "산지조합코드": "union_code", "산지조합명": "union_name"}
PAT = r"공동어시장|공동|어시장|선망|저인망|기선|정치망|부산"


def markets(pk: str) -> pd.DataFrame:
    split = str(split_date().date())
    parts = []
    last = (split_date() - pd.Timedelta(days=1)).strftime("%Y%m%d")
    for src, month, df in wr.iter_months(pk, list(COLS), until=last):  # 2023 이후 파일은 열지 않는다
        df = df.rename(columns=COLS)
        df = df[df.date < split]
        if df.empty:
            continue
        parts.append(df.drop(columns="date").drop_duplicates())
    return pd.concat(parts).drop_duplicates()


def main() -> None:
    for pk, label in (("15102791", "일별 위탁판매현황"), ("15102794", "위판장별어종별집계")):
        m = markets(pk)
        hit = m[m.market_name.str.contains(PAT) | m.union_name.str.contains(PAT)].sort_values("market_code")
        print(f"== {pk} {label} [2019–2022]: 위판장 {m.market_code.nunique()}곳, 산지조합 {m.union_code.nunique()}곳")
        print(f"  '공동어시장' 포함 위판장명·조합명: {int(m.market_name.str.contains('공동어시장').sum() + m.union_name.str.contains('공동어시장').sum())}건")
        print(f"  '선망'·'저인망'·'기선' 포함 조합: {sorted(m[m.union_name.str.contains('선망|저인망|기선')].union_name.unique())}")
        print("  검색어에 걸린 위판장:")
        print(hit.to_string(index=False))


if __name__ == "__main__":
    main()
