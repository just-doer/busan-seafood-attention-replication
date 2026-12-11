"""02_build: 위판 포털 파일(data/raw/wipan/<pk>/)을 월 단위 DataFrame으로 읽는 공용 함수.

- 2019–2021: 연 단위 zip 안에 월별 CSV 12개 (zip 항목 이름은 cp437로 저장된 cp949)
- 2022-01~ : 월 단위 CSV
- 인코딩 cp949, 머리 칸 앞뒤에 탭이 붙어 있어 정리한다. 값은 모두 문자열로 읽는다.
- 값을 작은따옴표로 감싼 파일이 있어 벗긴다. 위판일자가 YYYY-MM-DD(자리수 포함)가 아니면 멈춘다 (문자열 날짜 비교가 깨지지 않도록).
원자료는 읽기만 한다.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from src.common import path


def _decode(b: bytes) -> str:
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        return b.decode("cp949")


def read_csv_bytes(b: bytes, usecols: list[str] | None = None) -> pd.DataFrame:
    text = _decode(b)
    first = text.split("\n", 1)[0]
    names = [c.strip().strip('"').strip() for c in first.rstrip("\r").split(",")]
    names = [n for n in names]
    body = text.split("\n", 1)[1].encode("utf-8")
    ropt = pacsv.ReadOptions(column_names=names, autogenerate_column_names=False)
    copt = pacsv.ConvertOptions(column_types={n: pa.string() for n in names},
                                include_columns=usecols or None, strings_can_be_null=False)
    t = pacsv.read_csv(io.BytesIO(body), read_options=ropt, convert_options=copt)
    df = t.to_pandas()
    for c in df.columns:
        # 일부 파일(2023 이후 일별 파일 등)은 값을 작은따옴표로 감싼다: '2023-01-01' → 2023-01-01
        df[c] = df[c].str.strip().str.replace(r"^'(.*)'$", r"\1", regex=True).str.strip()
    if "위판일자" in df.columns:
        # 자리수까지 검사한다: '2019-1-2'처럼 to_datetime은 통과하지만 문자열 비교가 깨지는 값을 막는다 (Codex 리뷰 L1)
        bad = ~df["위판일자"].str.fullmatch(r"\d{4}-\d{2}-\d{2}") | pd.to_datetime(
            df["위판일자"], format="%Y-%m-%d", errors="coerce").isna()
        if bad.any():
            raise ValueError(f"위판일자 형식이 YYYY-MM-DD가 아닌 행 {int(bad.sum())}개")
    return df


def files(pk: str) -> list[Path]:
    d = path("raw") / "wipan" / pk
    return sorted(p for p in d.iterdir() if p.suffix in (".zip", ".csv"))


def iter_months(pk: str, usecols: list[str] | None = None,
                until: str | None = None) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """(원본 파일명, 월 항목 이름, DataFrame)을 월 단위로 돌려준다.
    until='20221231' 이면 파일기준일자가 그 날 이하인 파일만 연다 (확인 표본 파일은 열지 않음)."""
    for p in files(pk):
        if until is not None and p.stem > until:
            continue
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    try:
                        name = info.filename.encode("cp437").decode("cp949")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        name = info.filename
                    if not name.lower().endswith(".csv"):
                        continue
                    yield p.name, name, read_csv_bytes(z.read(info), usecols)
        else:
            yield p.name, p.name, read_csv_bytes(p.read_bytes(), usecols)
