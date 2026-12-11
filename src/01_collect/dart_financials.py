"""01_collect: 표본 기업 FY2021 연결 재무 주요계정 (OpenDART 단일회사 주요계정 fnlttSinglAcnt.json).

요청: bsns_year=2021, reprt_code=11011(사업보고서). 응답의 연결(CFS) 행에서 자산총계·부채총계·자본총계 당기 금액을 쓴다.
  부채비율(%) = 부채총계 / 자본총계 × 100 (한국 재무 관행의 정의). 로그 자산 = ln(자산총계, 원).
  연결(CFS) 재무제표가 없는 기업(응답에 OFS 행만 있음: 연결 대상 종속회사가 없어 별도 재무제표만 공시)은
  별도(OFS) 값을 쓰고 fs_div 열에 'OFS'로 남긴다 (2026-12-10, open_issues #21). 둘 다 없으면 멈춘다.
  응답의 접수번호(rcept_no) 앞 8자리 날짜가 2023-01-01 이전인지 검사한다 (FY2021 보고서, 확인 기간 정보 없음).
원응답: data/raw/dart/financials/<corp_code>_2021_11011.json (이미 있으면 다시 받지 않고 덮어쓰지 않음).
산출: data/interim/firm_financials_fy2021.csv
실행: python -m src.01_collect.dart_financials
"""
from __future__ import annotations

import importlib
import json
import math

import pandas as pd

from src.common import path, split_date

firms = importlib.import_module("src.01_collect.firms")

YEAR, REPRT = "2021", "11011"
ACCTS = {"자산총계": "assets", "부채총계": "liabilities", "자본총계": "equity"}


def fetch(corp_code: str) -> dict:
    d = path("raw") / "dart" / "financials"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{corp_code}_{YEAR}_{REPRT}.json"
    if not f.exists():
        j = firms.dart_get("fnlttSinglAcnt.json", corp_code=corp_code, bsns_year=YEAR, reprt_code=REPRT).json()
        f.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def amount(s: str) -> float:
    s = (s or "").replace(",", "").strip()
    return float(s) if s not in ("", "-") else math.nan


def main() -> None:
    fs = pd.read_csv(path("interim") / "firm_sample.csv", dtype=str)
    fs = fs[fs.include == "True"]
    rows = []
    for _, f in fs.iterrows():
        j = fetch(f.corp_code)
        rec = {"stock_code": f.stock_code, "corp_code": f.corp_code, "name": f["name"], "status": j.get("status"),
               "message": j.get("message")}
        lst = j.get("list", [])
        div = "CFS" if any(x.get("fs_div") == "CFS" for x in lst) else "OFS" if lst else ""
        cfs = [x for x in lst if x.get("fs_div") == div]
        rec["fs_div"] = div
        rec["rcept_no"] = cfs[0]["rcept_no"] if cfs else ""
        for nm, col in ACCTS.items():
            hit = [x for x in cfs if x.get("account_nm") == nm]
            rec[col] = amount(hit[0]["thstrm_amount"]) if len(hit) == 1 else math.nan
            rec[f"{col}_term"] = hit[0].get("thstrm_nm", "") if len(hit) == 1 else ""
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["debt_ratio"] = t.liabilities / t.equity * 100
    t["log_assets"] = t.assets.map(lambda v: math.log(v) if v > 0 else math.nan)
    t["check_assets_eq_liab_plus_equity"] = (t.assets - t.liabilities - t.equity).abs() <= 1
    filed = pd.to_datetime(t.rcept_no.str[:8], format="%Y%m%d", errors="coerce")
    t["rcept_date"] = filed.dt.date
    t.to_csv(path("interim") / "firm_financials_fy2021.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(t[["stock_code", "name", "status", "fs_div", "rcept_no", "assets", "liabilities", "equity", "debt_ratio",
             "check_assets_eq_liab_plus_equity"]].to_string(index=False))
    miss = t[t[["assets", "liabilities", "equity"]].isna().any(axis=1)]
    print(f"별도(OFS) 값을 쓴 기업 (연결 재무제표 없음): {t[t.fs_div == 'OFS'].name.tolist()}")
    assert miss.empty, f"재무 값 없는 기업: {miss.name.tolist()}"
    assert t.check_assets_eq_liab_plus_equity.all(), "자산과 부채+자본이 다름"
    assert (filed < split_date()).all(), "2023 이후 접수 보고서"
    print(f"접수일 범위: {min(filed)} ~ {max(filed)} (2023-01-01 이전이어야 함: {bool((filed < split_date()).all())})")


if __name__ == "__main__":
    main()
