"""03_attention: 빅카인즈 뉴스 기사 수 → 일별 패널 (data/final/attention_news_daily.parquet).

원자료: data/raw/bigkinds/NewsResult_<YYYYMMDD>-<YYYYMMDD>.xlsx (연구자가 빅카인즈 웹에서 받은 기사 목록, 읽기만 함).
  검색어: config attention.bigkinds.query. 파일당 건수 한도 attention.bigkinds.file_row_limit (20,000).
  엑셀에 시트 크기 정보가 없어 openpyxl 읽기 전용 모드에서 reset_dimensions()로 전체 행을 읽는다.

처리 (2026-12-10 연구자 지시, TASK_03):
1. 파일 이름의 기간으로 이어 붙임을 점검한다: 첫 파일 시작 = period.start, 마지막 파일 끝 = period.end,
   다음 파일 시작 = 앞 파일 끝 + 1일 (겹침·빈 구간이 있으면 멈춘다). 기사 일자가 파일 기간 밖이면 센다.
   건수가 한도와 정확히 같은 파일은 잘렸을 수 있어 표시한다 (hit_row_limit).
2. 같은 기사가 두 번 들어가면 '뉴스 식별자'(기사 ID)로 지운다 (처음 것 유지).
3. 일별 기사 수: period.start ~ period.end 모든 달력일, 기사가 없는 날은 0.
   - n_news_analysis: ID 중복을 지운 기사 중 빅카인즈 '분석제외 여부'가 빈 기사 (**주 지표**, 2026-12-10 연구자 결정,
     open_issues #19, config attention.bigkinds.main_count)
   - n_news: ID 중복을 지운 모든 기사 (강건성 검정용 보조 열, 표시 기사 포함)

확인 표본 잠금: 2023 이후 파일·행은 행 수, 시작일·종료일, ID 중복 개수만 출력한다.
산출: data/final/attention_news_daily.parquet, data/interim/bigkinds_files.csv (파일별 기록)
실행: python -m src.03_attention.news_daily
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from src.common import load_config, path, split_date

FNAME = re.compile(r"NewsResult_(\d{8})-(\d{8})\.xlsx")
COLS = {"뉴스 식별자": "news_id", "일자": "date", "분석제외 여부": "excl_flag"}
ID_PAT = r"\d{8}\.\d{17}"  # 언론사코드 8자리 . 일시 17자리 (2019–2022 파일에서 모두 이 형식)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_file(p: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(p, read_only=True)
    try:
        if len(wb.worksheets) != 1:
            raise ValueError(f"{p.name}: 시트 {len(wb.worksheets)}개 (1개여야 함)")
        ws = wb.worksheets[0]
        ws.reset_dimensions()
        it = ws.iter_rows(values_only=True)
        hdr = list(next(it))
        miss = [c for c in COLS if c not in hdr]
        if miss:
            raise ValueError(f"{p.name}: 열 없음 {miss}")
        idx = [hdr.index(c) for c in COLS]
        rows = [[r[i] for i in idx] for r in it if any(v is not None for v in r)]
    finally:
        wb.close()
    df = pd.DataFrame(rows, columns=list(COLS.values()))
    for c in df.columns:
        df[c] = df[c].map(lambda v: "" if v is None else str(v).strip())
    return df


def main() -> None:
    cfg = load_config()
    per, bk = cfg["period"], cfg["attention"]["bigkinds"]
    split = split_date()
    files = sorted(path("raw").joinpath("bigkinds").glob("*.xlsx"))
    if not files:
        raise FileNotFoundError("data/raw/bigkinds/*.xlsx 없음")

    recs, parts = [], []
    for p in files:
        m = FNAME.fullmatch(p.name)
        if not m:
            raise ValueError(f"파일 이름 형식이 아님: {p.name}")
        s, e = (pd.Timestamp(x) for x in m.groups())
        df = read_file(p)
        bad_date = ~df.date.str.fullmatch(r"\d{8}")
        bad_id = ~df.news_id.str.fullmatch(ID_PAT)
        if bad_date.any() or bad_id.any():
            raise ValueError(f"{p.name}: 일자 형식 오류 {int(bad_date.sum())}, 기사 ID 형식 오류(빈 값 포함) {int(bad_id.sum())}")
        df["date"] = pd.to_datetime(df.date, format="%Y%m%d")
        df["file"] = p.name
        df["file_order"] = len(recs)
        recs.append({"file": p.name, "nominal_start": s.date(), "nominal_end": e.date(), "sha256": sha256(p),
                     "rows": len(df), "hit_row_limit": len(df) == bk["file_row_limit"],
                     "date_start": df.date.min().date(), "date_end": df.date.max().date(),
                     "rows_outside_nominal": int(((df.date < s) | (df.date > e)).sum()),
                     "ids_dup_within_file": int(df.news_id.duplicated().sum())})
        parts.append(df)
    fl = pd.DataFrame(recs).sort_values("nominal_start").reset_index(drop=True)

    # 1. 기간 이어 붙임 점검
    gaps = []
    if pd.Timestamp(fl.nominal_start.iloc[0]) != pd.Timestamp(per["start"]):
        gaps.append(f"첫 파일 시작 {fl.nominal_start.iloc[0]} ≠ {per['start']}")
    if pd.Timestamp(fl.nominal_end.iloc[-1]) != pd.Timestamp(per["end"]):
        gaps.append(f"마지막 파일 끝 {fl.nominal_end.iloc[-1]} ≠ {per['end']}")
    for a, b in zip(fl.itertuples(), fl.iloc[1:].itertuples()):
        nxt = pd.Timestamp(a.nominal_end) + pd.Timedelta(days=1)
        if pd.Timestamp(b.nominal_start) != nxt:
            kind = "겹침" if pd.Timestamp(b.nominal_start) < nxt else "빈 구간"
            gaps.append(f"{kind}: {a.file} 끝 {a.nominal_end} → {b.file} 시작 {b.nominal_start}")
    assert not gaps, gaps
    assert (fl.rows_outside_nominal == 0).all(), "파일 기간 밖 기사가 있음"
    fl.to_csv(path("interim") / "bigkinds_files.csv", index=False, encoding="utf-8-sig")

    # 2. 기사 ID 중복 제거
    a = pd.concat(parts, ignore_index=True).sort_values(["file_order"], kind="stable")
    a["sample"] = np.where(a.date < split, "discovery", "confirm")
    dup = a.news_id.duplicated()
    dup_info = {lab: int((dup & (a["sample"] == lab)).sum()) for lab in ("discovery", "confirm")}
    conflict = int((a.groupby("news_id").date.nunique() > 1).sum())  # 같은 ID에 다른 일자
    a = a[~dup].copy()
    assert not a.news_id.duplicated().any()

    # 3. 일별 기사 수 (모든 달력일, 없는 날 0)
    cal = pd.DataFrame({"date": pd.date_range(per["start"], per["end"], freq="D")})
    a["analysis"] = a.excl_flag == ""
    cnt = a.groupby("date").agg(n_news=("news_id", "size"), n_news_analysis=("analysis", "sum"))
    d = cal.join(cnt, on="date")
    d[["n_news", "n_news_analysis"]] = d[["n_news", "n_news_analysis"]].fillna(0).astype(int)
    d.insert(1, "sample", np.where(d.date < split, "discovery", "confirm"))
    assert not d.date.duplicated().any() and len(d) == len(cal)
    assert int(d.n_news.sum()) == len(a)
    out = path("final")
    d.to_parquet(out / "attention_news_daily.parquet", index=False)

    # 보고: 2023 이후는 행 수·시작일·종료일·ID 중복만
    print(f"검색어: {bk['query']}")
    print("파일 (기간은 파일 이름, 시작·종료는 실제 기사 일자):")
    show = fl[["file", "nominal_start", "nominal_end", "rows", "hit_row_limit", "date_start", "date_end",
               "rows_outside_nominal", "ids_dup_within_file"]]
    print(show.to_string(index=False))
    lim = fl[fl.hit_row_limit]
    print(f"건수 = {bk['file_row_limit']:,} (잘렸을 수 있음): {lim.file.tolist() if len(lim) else '없음'}")
    print(f"기간 이어 붙임: {fl.nominal_start.iloc[0]} ~ {fl.nominal_end.iloc[-1]}, 겹침·빈 구간 없음")
    print(f"기사 ID 중복 제거: 2019–2022 {dup_info['discovery']} / 2023~ {dup_info['confirm']}, 같은 ID에 다른 일자 {conflict}")
    dd, dc = d[d["sample"] == "discovery"], d[d["sample"] == "confirm"]
    ad = a[a["sample"] == "discovery"]
    print(f"\nattention_news_daily: 행 {len(d):,} (2019–2022 {len(dd):,} / 2023~ {len(dc):,}), 키 중복 0")
    print(f"  2023~: {dc.date.min().date()} ~ {dc.date.max().date()}, 기사 {int(dc.n_news.sum()):,}건 (ID 중복 제거 뒤 행 수)")
    print(f"  [2019–2022] 기사 {len(ad):,}건, 기사 있는 날 {int((dd.n_news > 0).sum())} / 0인 날 {int((dd.n_news == 0).sum())}, "
          f"하루 최대 {int(dd.n_news.max())} ({dd.loc[dd.n_news.idxmax(), 'date'].date()})")
    mc = bk["main_count"]
    print(f"  [2019–2022] 주 지표 {mc}: 합 {int(dd[mc].sum()):,}, 기사 있는 날 {int((dd[mc] > 0).sum())} / 0인 날 "
          f"{int((dd[mc] == 0).sum())}, 하루 최대 {int(dd[mc].max())} ({dd.loc[dd[mc].idxmax(), 'date'].date()})")
    idd = ad.news_id.str[9:17] != ad.date.dt.strftime("%Y%m%d")
    print(f"  [2019–2022] 분석제외 표시: {ad.excl_flag.replace('', '(없음)').value_counts().to_dict()}, "
          f"n_news_analysis 합 {int(dd.n_news_analysis.sum()):,}; 기사 ID 날짜 ≠ 일자 {int(idd.sum())}")
    yr = ad.groupby(ad.date.dt.year).size()
    print(f"  [2019–2022] 연도별 기사 수: {yr.to_dict()}")


if __name__ == "__main__":
    main()
