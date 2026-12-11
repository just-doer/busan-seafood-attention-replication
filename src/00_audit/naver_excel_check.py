"""00_audit: 네이버 데이터랩 웹 엑셀 두 파일의 형식·날짜 범위·결측 점검.

확인 표본 잠금: 2023-01-01 이후 행은 시작일·종료일만 기록한다.
형식·결측·기술통계는 2019–2022 행으로만 낸다 (full 파일도 2022-12-31까지만 본다).

입력: data/raw/naver/*.xlsx (읽기만), data/interim/naver/search_<window>.parquet (01_collect.naver_datalab 산출)
실행: python -m src.00_audit.naver_excel_check
"""
from __future__ import annotations

import importlib
import warnings

import pandas as pd

from src.common import path, split_date

nd = importlib.import_module("src.01_collect.naver_datalab")
warnings.filterwarnings("ignore", message="Workbook contains no default style")


def main() -> None:
    split = split_date()
    files = sorted(path("raw").joinpath("naver").glob("*.xlsx"))
    for p in files:
        sheets = pd.read_excel(p, sheet_name=None, header=None, dtype=object)
        assert len(sheets) == 1, f"{p.name}: 시트 {len(sheets)}개 (1개여야 함)"
        g = next(iter(sheets.values()))
        hdr_i = next(i for i in range(len(g)) if "날짜" in [nd._cell(v) for v in g.iloc[i]])
        hdr = [nd._cell(v) for v in g.iloc[hdr_i]]
        meta = {nd._cell(g.iat[i, 0]): nd._cell(g.iat[i, 1]) for i in range(hdr_i)}
        body = g.iloc[hdr_i + 1:].reset_index(drop=True)
        dcols = [j for j, h in enumerate(hdr) if h == "날짜"]
        dates = pd.to_datetime(body[dcols[0]].map(nd._cell), errors="coerce")
        same_dates = all((body[j].map(nd._cell) == body[dcols[0]].map(nd._cell))[dates < split].all() for j in dcols)
        df, _ = nd.parse_workbook(p)
        window = nd.classify_window(df)
        series = nd.classify_series(sorted(df["group"].unique()))

        print(f"== {p.name}  (series={series}: {nd.SERIES_ROLE[series]}, window={window})")
        print(f"  시트 {list(sheets)} | 머리행 {hdr_i + 1}행 | 열 {hdr}")
        print("  메타: " + " / ".join(f"{k}={v}" for k, v in meta.items() if k != "url"))
        print(f"  수록 시작·종료: {dates.min().date()} ~ {dates.max().date()}")

        disc_mask = dates < split
        b = body[disc_mask]
        d = dates[disc_mask]
        print(f"  [2019–2022] 날짜 열 {len(dcols)}개 행마다 동일: {same_dates} | 값 셀 형식: "
              f"{sorted({type(v).__name__ for j in dcols for v in b[j + 1]})}")
        full_days = pd.date_range(d.min(), split - pd.Timedelta(days=1))
        print(f"  [2019–2022] 행 {len(b)} / 달력일 {len(full_days)} | 빠진 날 {len(full_days.difference(d))} | "
              f"중복 날짜 {int(d.duplicated().sum())} | 날짜 파싱 실패 {int(dates.isna().sum())}")
        for j in dcols:
            v = b[j + 1].map(nd._cell)
            num = pd.to_numeric(v, errors="coerce")
            print(f"    {hdr[j + 1]}: 빈칸 {int((v == '').sum())}, 숫자 아님 {int((num.isna() & (v != '')).sum())}, "
                  f"음수 {int((num < 0).sum())}", end="")
            if window == "discovery":
                print(f", 0인 날 {int((num == 0).sum())}, 최댓값 {num.max():g} ({d[num.idxmax()].date()})", end="")
            print()

        pq = pd.read_parquet(path("interim") / "naver" / f"search_{series}_{window}.parquet")
        pq = pq[pq.date < split]
        dd = df[df.date < split]
        same = dd.sort_values(["group", "date"]).reset_index(drop=True)[["group", "date", "ratio"]].equals(
            pq.sort_values(["group", "date"]).reset_index(drop=True)[["group", "date", "ratio"]])
        print(f"  interim parquet(2019–2022)와 원 엑셀 일치: {same}")


if __name__ == "__main__":
    main()
