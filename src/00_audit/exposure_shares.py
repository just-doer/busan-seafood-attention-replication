"""00_audit: 기업별 FY2021 매출 중 노출 유형(exposure_class) 비중.

입력
  - inputs/product_species_map_final.csv  (연구자 확정 분류, 읽기만)
  - data/interim/dart_sales_tables.json    (01_collect.dart_sales 가 펼친 '매출 및 수주상황' 표)
계산
  - 품목 행마다 FY2021(당기) 금액: 첫 기수 열(제N기 / YYYY년)에서 '합계'·'소계' 행 값,
    없으면 수출·내수 등 하위 행의 합. 기수 열이 없는 표(사조산업)는 '합계' 열.
  - 분모 (2026-12-10 연구자 확정): 품목 행 금액의 단순합 (내부거래·연결조정 차감 전) = 주분석.
    공시 총계 기준 비중은 강건성 검정용으로만 따로 쓴다 (내부거래·연결조정은 유형에 배분하지 않으므로 합이 100이 아님).
  - 확정본에 없는 매출 행은 '미매핑'으로 분모에 넣고 경고한다 (확정 후 0이어야 함).
  - 금액이 없는 설명 표(사조씨푸드 table 2)의 매핑 행은 금액 없음으로 빠진다.
산출
  - data/interim/exposure_items_fy2021.csv  (품목 행별 금액·분류)
  - data/interim/exposure_shares_fy2021.csv          (기업 × 유형 비중, 주분석: 품목 단순합 분모)
  - data/interim/exposure_shares_fy2021_reported.csv (강건성: 공시 총계 분모)
"""
from __future__ import annotations

import importlib
import json
import re

import pandas as pd

from src.common import ROOT, path

ds = importlib.import_module("src.01_collect.dart_sales")

CLASSES = ["원양", "연근해양식", "가공_연육", "가공_기타", "제외", "보류", "미매핑"]
PERIOD_HDR = re.compile(r"제\d+기|\d{4}년")
SUBTOTAL = re.compile(r"^(합계|소계)$")


def amount(s: str) -> float:
    s = (s or "").replace(",", "").strip()
    if s in ("", "-"):
        return 0.0
    neg = s.startswith("(") and s.endswith(")")
    v = float(s.strip("()"))
    return -v if neg else v


def table_items(grid: list[list[str]]) -> tuple[list[dict], float | None]:
    """품목 행별 FY2021 금액과 공시 총계."""
    norm = ds.norm
    hdr_i = next((i for i, row in enumerate(grid) if any(ds.PRODUCT_HDR.match(norm(c)) for c in row)), None)
    if hdr_i is None:
        return [], None
    hdr = [norm(c) for c in grid[hdr_i]]
    pcol = next(j for j, h in enumerate(hdr) if ds.PRODUCT_HDR.match(h))
    scol = next((j for j, h in enumerate(hdr) if ds.SEGMENT_HDR.search(h) and j != pcol), None)
    tcol = next((j for j, h in enumerate(hdr) if ds.TYPE_HDR.search(h) and j not in (pcol, scol)), None)
    acol = next((j for j, h in enumerate(hdr) if j > pcol and PERIOD_HDR.search(h)), None)
    if acol is not None:
        split = pcol + 1 if acol == pcol + 2 else None
    else:  # 기수 열 없이 해외/국내/합계 열로 된 표
        acol = next((j for j, h in enumerate(hdr) if j > pcol and h == "합계"), None)
        split = None
    if acol is None:
        return [], None

    groups: dict[tuple, dict] = {}
    reported = None
    for row in grid[hdr_i + 1:]:
        if acol >= len(row):
            continue
        seg = row[scol] if scol is not None else ""
        typ = row[tcol] if tcol is not None else ""
        prod = row[pcol]
        lab = norm(row[split]) if split is not None else "합계"
        if ds.TOTAL_ROW.match(norm(seg)) or ds.TOTAL_ROW.match(norm(typ)) or ds.TOTAL_ROW.match(norm(prod)):
            keys = [norm(x) for x in (seg, typ, prod) if norm(x)]
            if keys and all(k in ("합계", "총합계") for k in keys) and SUBTOTAL.match(lab):
                reported = amount(row[acol])
            continue
        if ds.PRODUCT_HDR.match(norm(prod)):
            continue
        g = groups.setdefault((seg, typ, prod), {"sub": None, "parts": 0.0})
        if SUBTOTAL.match(lab):
            g["sub"] = amount(row[acol])
        else:
            g["parts"] += amount(row[acol])
    items = [{"segment": k[0], "sales_type": k[1], "product_text": k[2],
              "amount": v["sub"] if v["sub"] is not None else v["parts"]} for k, v in groups.items()]
    return items, reported


def main() -> None:
    m = pd.read_csv(ROOT / "inputs" / "product_species_map_final.csv", dtype=str,
                    encoding="utf-8-sig").fillna("")
    bad = set(m.exposure_class) - set(CLASSES)
    assert not bad, f"알 수 없는 exposure_class: {bad}"
    key = ["rcept_no", "segment", "sales_type", "product_text"]
    assert not m.duplicated(key).any(), "확정본에 같은 키 중복"

    tables = json.loads((path("interim") / "dart_sales_tables.json").read_text(encoding="utf-8"))
    rows, totals = [], {}
    for t in tables:
        if t["fy"] != 2021 or t["rcept_no"] not in set(m.rcept_no):
            continue
        items, reported = table_items(t["grid"])
        if not items:
            continue
        if reported is not None:
            totals[t["rcept_no"]] = reported
        for it in items:
            rows.append({"stock_code": t["stock_code"], "name": t["name"], "rcept_no": t["rcept_no"],
                         "table_idx": t["table_idx"], **it})
    it = pd.DataFrame(rows)
    it = it.merge(m[key + ["exposure_class", "confidence", "class_note"]], on=key, how="left")
    it["exposure_class"] = it.exposure_class.fillna("미매핑")

    no_amt = m.merge(it[key], on=key, how="left", indicator=True)
    no_amt = no_amt[no_amt._merge == "left_only"]

    out = path("interim")
    it.to_csv(out / "exposure_items_fy2021.csv", index=False, encoding="utf-8-sig")

    sh = it.pivot_table(index=["stock_code", "name", "rcept_no"], columns="exposure_class", values="amount",
                        aggfunc="sum", fill_value=0.0).reindex(columns=CLASSES, fill_value=0.0)
    gross = sh.sum(axis=1)
    pct = sh.div(gross, axis=0).mul(100)  # 계산용은 반올림하지 않는다 (Codex 리뷰 L3). 표시할 때만 반올림
    pct["품목합(분모)"] = gross
    pct["공시총계"] = [totals.get(r) for r in pct.index.get_level_values("rcept_no")]
    pct = pct.reset_index()
    pct.to_csv(out / "exposure_shares_fy2021.csv", index=False, encoding="utf-8-sig")

    rep = pd.Series([totals.get(r) for r in sh.index.get_level_values("rcept_no")], index=sh.index)
    assert rep.notna().all(), "공시 총계를 못 읽은 기업이 있음"
    rob = sh.div(rep, axis=0).mul(100)
    rob["공시총계(분모)"] = rep
    rob["차감·조정(%)"] = ((rep - gross) / rep).mul(100).round(1)
    rob = rob.reset_index()
    rob.to_csv(out / "exposure_shares_fy2021_reported.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print(pct.drop(columns="rcept_no").round(1).to_string(index=False))
    n_un = int((it.exposure_class == "미매핑").sum())
    print(f"\n확정본 {len(m)}행 | 미매핑 {n_un}행 | 보류 {int((m.exposure_class == '보류').sum())}행")
    if n_un:
        print("경고: 확정본에 없는 매출 행이 있음")
    print("\n강건성 (공시 총계 분모):")
    print(rob.drop(columns="rcept_no").to_string(index=False))
    print("\n미매핑 행:")
    print(it[it.exposure_class == "미매핑"][["name", "segment", "sales_type", "product_text", "amount"]].to_string(index=False))
    print("\n금액 없는 확정본 행 (설명 표 등):")
    print(no_amt[["name", "segment", "sales_type", "product_text", "exposure_class"]].to_string(index=False))


if __name__ == "__main__":
    main()
