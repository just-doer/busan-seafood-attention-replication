"""02_build: 기업 특성 표 (FY2021, 기업당 1행) → data/final/firm_chars_fy2021.parquet

입력: data/interim/firm_financials_fy2021.csv (python -m src.01_collect.dart_financials)
열: stock_code, name, fs_div (CFS 연결 / OFS 별도: 연결 재무제표가 없는 기업, open_issues #21), rcept_no,
    assets(원), log_assets, liabilities, equity, debt_ratio(% = 부채총계/자본총계×100)
FY2021 사업보고서(2022년 접수) 값이라 확인 기간 정보가 없다. 날짜 열이 없는 고정 표이므로 04_split은 발견용 폴더에만 복사한다.
분석에서는 기업 패널(panel_firm)과 stock_code로 붙인다 (05 단계, 공용 로더로 둘 다 읽음).
실행: python -m src.02_build.firm_chars
"""
from __future__ import annotations

import pandas as pd

from src.common import path

COLS = ["stock_code", "name", "fs_div", "rcept_no", "assets", "log_assets", "liabilities", "equity", "debt_ratio"]


def main() -> None:
    t = pd.read_csv(path("interim") / "firm_financials_fy2021.csv", dtype={"stock_code": str, "corp_code": str, "rcept_no": str})
    fs = pd.read_csv(path("interim") / "firm_sample.csv", dtype=str)
    need = set(fs[fs.include == "True"].stock_code)
    assert set(t.stock_code) == need, "표본 기업과 재무 표 기업이 다름"
    assert not t.stock_code.duplicated().any() and t[COLS[4:]].notna().all().all()
    t[COLS].to_parquet(path("final") / "firm_chars_fy2021.parquet", index=False)
    print(f"firm_chars_fy2021: {len(t)}개사, 연결 {int((t.fs_div == 'CFS').sum())} / 별도 {int((t.fs_div == 'OFS').sum())}")


if __name__ == "__main__":
    main()
