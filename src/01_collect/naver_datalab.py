"""01_collect: 네이버 데이터랩 검색어 트렌드 — 웹에서 내려받은 엑셀을 읽는다.

**주 경로** (2026-12-10 연구자 확정). 연구자가 웹 데이터랩(datalab.naver.com)에서 일간 엑셀을 받아 data/raw/naver/에 둔다.
API 모듈(src.01_collect.naver_datalab_api)은 예비용으로만 남긴다.
데이터랩 지수는 '조회 기간 안의 최댓값 = 100'으로 정규화되므로 조회 기간별로 파일을 따로 받는다.
  - discovery: period.start ~ 분할일 전날 (2019-01-01 ~ 2022-12-31) → 발견 표본 단독 정규화
  - full     : period.start ~ period.end (2019-01-01 ~ 2025-12-31) → 확인 표본 포함, 04_split 전까지 통계 금지
창(window)은 파일명이 아니라 파일 안 날짜 범위로 판정한다. 범위가 둘 중 어느 것과도 맞지 않으면 멈춘다.

엑셀 배치는 가정하지 않고 다음만 요구한다: 어떤 행에 '날짜' 머리칸이 있고, 그 오른쪽 칸이 검색어 그룹명이다.
'날짜' 칸이 그룹마다 반복되는 배치(날짜|그룹1|날짜|그룹2…)와 한 번만 있는 배치(날짜|그룹1|그룹2…)를 모두 읽는다.
머리행 위의 행(조회 조건 등)은 메타데이터로 함께 저장한다.

계열(series)은 파일 안 그룹명으로 판정한다 (2026-12-10 연구자 결정, open_issues #13):
  - main : config attention.naver_main_groups (세 단어를 한 주제어 '처리수관심'으로 묶음) → 주 관심 지표
  - words: config attention.naver_groups (단어별 세 그룹) → 보조 지표
그룹이 둘 중 어느 것과도 같지 않거나, 같은 (계열, 창) 파일이 둘이면 멈춘다.

원자료(data/raw/naver/*.xlsx)는 읽기만 한다. 산출: data/interim/naver/search_<series>_<window>.parquet (+ _meta.json)

실행: python -m src.01_collect.naver_datalab [--raw-dir data/raw/naver]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.common import ROOT, load_config, path, split_date


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cell(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def parse_workbook(p: Path) -> tuple[pd.DataFrame, list[str]]:
    """엑셀 한 파일 → (long DataFrame[group, date, ratio], 머리행 위 메타 문자열 목록)."""
    sheets = pd.read_excel(p, sheet_name=None, header=None, dtype=object)
    found = []
    for sname, g in sheets.items():
        for i in range(len(g)):
            row = [_cell(v) for v in g.iloc[i].tolist()]
            if "날짜" in row:
                found.append((sname, i, row))
                break
    if len(found) != 1:
        raise ValueError(f"{p.name}: '날짜' 머리행이 있는 시트가 {len(found)}개 (1개여야 함)")
    sname, hdr_i, hdr = found[0]
    g = sheets[sname]
    meta = [" | ".join(c for c in (_cell(v) for v in g.iloc[i].tolist()) if c) for i in range(hdr_i)]
    meta = [m for m in meta if m]

    date_cols = [j for j, h in enumerate(hdr) if h == "날짜"]
    pairs = []  # (date_col, value_col, group)
    if len(date_cols) > 1:
        for j in date_cols:
            if j + 1 >= len(hdr) or not hdr[j + 1] or hdr[j + 1] == "날짜":
                raise ValueError(f"{p.name}: '날짜' 열 {j} 오른쪽에 그룹명이 없음")
            pairs.append((j, j + 1, hdr[j + 1]))
    else:
        j = date_cols[0]
        for k in range(j + 1, len(hdr)):
            if hdr[k]:
                pairs.append((j, k, hdr[k]))
    if not pairs:
        raise ValueError(f"{p.name}: 그룹 열을 찾지 못함")

    body = g.iloc[hdr_i + 1:]
    rows = []
    for dc, vc, grp in pairs:
        d = pd.to_datetime(body.iloc[:, dc], errors="coerce")
        v = pd.to_numeric(body.iloc[:, vc], errors="coerce")
        part = pd.DataFrame({"group": grp, "date": d, "ratio": v}).dropna(subset=["date"])
        if part["ratio"].isna().any():
            raise ValueError(f"{p.name}: 그룹 '{grp}'에 숫자가 아닌 값 {int(part['ratio'].isna().sum())}개")
        rows.append(part)
    df = pd.concat(rows, ignore_index=True)
    if df.duplicated(["group", "date"]).any():
        raise ValueError(f"{p.name}: (그룹, 날짜) 중복")
    return df, meta


SERIES_ROLE = {"main": "주 관심 지표", "words": "보조 지표"}


def classify_series(groups: list[str]) -> str:
    att = load_config()["attention"]
    sets = {"main": set(att["naver_main_groups"]), "words": set(att["naver_groups"])}
    for s, g in sets.items():
        if set(groups) == g:
            return s
    raise ValueError(f"그룹 {groups}이 main {sorted(sets['main'])}·words {sorted(sets['words'])} 어느 쪽과도 다름")


def classify_window(df: pd.DataFrame) -> str:
    cfg = load_config()["period"]
    start = pd.Timestamp(cfg["start"])
    windows = {"discovery": split_date() - pd.Timedelta(days=1), "full": pd.Timestamp(cfg["end"])}
    lo, hi = df["date"].min(), df["date"].max()
    for name, end in windows.items():
        if lo == start and hi == end:
            return name
    raise ValueError(f"날짜 범위 {lo.date()}~{hi.date()}가 discovery({start.date()}~{windows['discovery'].date()})·"
                     f"full({start.date()}~{windows['full'].date()}) 어느 쪽과도 맞지 않음")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(path("raw") / "naver"))
    a = ap.parse_args()
    raw_dir = Path(a.raw_dir)
    files = sorted(list(raw_dir.glob("*.xlsx")) + list(raw_dir.glob("*.xls")))
    if not files:
        raise SystemExit(f"엑셀 파일 없음: {raw_dir}")

    out_dir = path("interim") / "naver"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple[str, str], str] = {}
    for p in files:
        df, meta = parse_workbook(p)
        w = classify_window(df)
        groups = sorted(df["group"].unique())
        s = classify_series(groups)
        if (s, w) in seen:
            raise ValueError(f"'{s}/{w}' 파일이 둘: {seen[(s, w)]}, {p.name}")
        seen[(s, w)] = p.name
        df["series"], df["window"], df["source_file"] = s, w, p.name
        stem = f"search_{s}_{w}"
        df.to_parquet(out_dir / f"{stem}.parquet", index=False)
        info = {"series": s, "role": SERIES_ROLE[s], "window": w,
                "source_file": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                "sha256": sha256(p), "groups": groups, "meta_rows": meta,
                "start": str(df["date"].min().date()), "end": str(df["date"].max().date())}
        (out_dir / f"{stem}_meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{s}/{w}] {p.name} → {stem}.parquet | 그룹 {groups} | 시작 {info['start']} 종료 {info['end']}")
        if w == "discovery":  # 통계는 발견 표본 창에서만
            full_days = pd.date_range(info["start"], info["end"], freq="D")
            for grp, gdf in df.groupby("group"):
                print(f"   {grp}: 일수 {gdf['date'].nunique()}/{len(full_days)}, 0값 일수 {int((gdf['ratio'] == 0).sum())}")
    missing = {(s, w) for s in SERIES_ROLE for w in ("discovery", "full")} - set(seen)
    if missing:
        print(f"  아직 없는 창: {sorted(missing)}")


if __name__ == "__main__":
    main()
