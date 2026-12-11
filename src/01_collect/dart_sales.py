"""01_collect: 사업보고서 '매출 및 수주상황'의 품목별 매출 표 추출 (OpenDART document.xml).

노출도 기준값: FY2021 사업보고서 하나로 고정 (확인 기간 2023~ 이전에 측정된 값, 2026-12-10 연구자 결정).
FY2019·FY2020은 구양식이라 추출하지 않는다 (logs/open_issues.md #8).
원문 zip은 data/raw/dart/document/<접수번호>.zip (덮어쓰지 않음).
표는 ROWSPAN/COLSPAN을 펼친 격자로 바꾼 뒤, 머리행에서 품목 열(품목/주요제품/제품명)을 찾아 행마다 뽑는다.
한계: '매출' 이 들어간 <TITLE> 절만 읽는다. FY2021 양식에는 "4. 매출 및 수주상황" 절이 있지만,
      FY2020 이전 양식은 "II. 사업의 내용"이 하위 TITLE 없이 한 덩어리라 지금은 추출하지 않는다 (상태 파일에 기록).
산출: data/interim/dart_sales_products.csv (기업·연도·표·행별 부문/매출유형/품목 원문),
      data/interim/dart_sales_tables.json (펼친 격자 전체, 검토용),
      data/interim/dart_sales_reports.csv (보고서별 처리 상태)

실행: python -m src.01_collect.dart_sales
"""
from __future__ import annotations

import importlib
import io
import json
import re
import zipfile

import pandas as pd
from bs4 import BeautifulSoup

from src.common import path

firms = importlib.import_module("src.01_collect.firms")

FISCAL_YEARS = [2021]
FILING_RANGE = ("20220101", "20221231")  # FY2021 보고서와 그 정정본 (모두 2023년 이전 제출)
PRODUCT_HDR = re.compile(r"^(품목|품목명|주요제품|주요품목|제품명|품명|주요제품및서비스|제품)$")
SEGMENT_HDR = re.compile(r"(사업)?부문|사업부")
TYPE_HDR = re.compile(r"매출유형|구분|유형")
TOTAL_ROW = re.compile(r"^(총?합계|소계|총계|단순합계|연결조정|내부거래|조정|계|합|.*매출계)$")


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def annual_reports(corp_code: str) -> pd.DataFrame:
    j = firms.dart_get("list.json", corp_code=corp_code, bgn_de=FILING_RANGE[0], end_de=FILING_RANGE[1],
                       pblntf_detail_ty="A001", page_count=100).json()
    rows = []
    for x in j.get("list", []):
        m = re.search(r"사업보고서\s*\((\d{4})\.(\d{2})\)", x["report_nm"])
        if m and int(m.group(1)) in FISCAL_YEARS:
            rows.append({"fy": int(m.group(1)), "fy_month": m.group(2), "rcept_no": x["rcept_no"],
                         "report_nm": x["report_nm"], "rcept_dt": x["rcept_dt"]})
    df = pd.DataFrame(rows, columns=["fy", "fy_month", "rcept_no", "report_nm", "rcept_dt"])
    # 같은 회계연도에 정정 보고서가 있으면 가장 늦게 접수된 것
    return df.sort_values("rcept_no").groupby("fy").tail(1).sort_values("fy")


def fetch_document(rcept_no: str) -> bytes:
    d = path("raw") / "dart" / "document"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{rcept_no}.zip"
    if out.exists():
        return out.read_bytes()
    r = firms.dart_get("document.xml", rcept_no=rcept_no)
    if r.content[:2] != b"PK":
        raise RuntimeError(f"document.xml 오류 응답: {r.text[:200]}")
    out.write_bytes(r.content)
    return r.content


def main_document(zbytes: bytes, rcept_no: str) -> BeautifulSoup:
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        raw = z.read(f"{rcept_no}.xml")  # 본문. {rcept_no}_00xxx.xml 은 감사보고서 등 첨부
    try:  # 선언은 utf-8이어도 실제는 cp949인 원문이 있다
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp949", errors="replace")
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)
    return BeautifulSoup(text, "xml")


def table_grid(tb) -> list[list[str]]:
    """ROWSPAN/COLSPAN을 펼친 격자."""
    grid: dict[tuple[int, int], str] = {}
    for r, tr in enumerate(tb.find_all("TR")):
        c = 0
        for cell in tr.find_all(["TD", "TH", "TE", "TU"], recursive=False):
            while (r, c) in grid:
                c += 1
            rs = int(cell.get("ROWSPAN", cell.get("rowspan", 1)) or 1)
            cs = int(cell.get("COLSPAN", cell.get("colspan", 1)) or 1)
            txt = cell.get_text(" ", strip=True)
            for dr in range(rs):
                for dc in range(cs):
                    grid[(r + dr, c + dc)] = txt
            c += cs
    if not grid:
        return []
    nr, nc = max(k[0] for k in grid) + 1, max(k[1] for k in grid) + 1
    return [[grid.get((r, c), "") for c in range(nc)] for r in range(nr)]


def sales_tables(soup: BeautifulSoup) -> list[dict]:
    out = []
    for t in soup.find_all("TITLE"):
        title = t.get_text(strip=True)
        if not re.search(r"매출", title):
            continue
        for k, tb in enumerate(t.parent.find_all("TABLE")):
            g = table_grid(tb)
            if g:
                out.append({"section": title, "table_idx": k, "grid": g})
    return out


def extract_products(grid: list[list[str]]) -> list[dict]:
    hdr_i = next((i for i, row in enumerate(grid) if any(PRODUCT_HDR.match(norm(c)) for c in row)), None)
    if hdr_i is None:
        return []
    hdr = [norm(c) for c in grid[hdr_i]]
    pcol = next(j for j, h in enumerate(hdr) if PRODUCT_HDR.match(h))
    scol = next((j for j, h in enumerate(hdr) if SEGMENT_HDR.search(h) and j != pcol), None)
    tcol = next((j for j, h in enumerate(hdr) if TYPE_HDR.search(h) and j not in (pcol, scol)), None)
    rows, seen = [], set()
    for row in grid[hdr_i + 1:]:
        prod = row[pcol] if pcol < len(row) else ""
        seg = row[scol] if scol is not None and scol < len(row) else ""
        typ = row[tcol] if tcol is not None and tcol < len(row) else ""
        if not prod or TOTAL_ROW.match(norm(prod)) or PRODUCT_HDR.match(norm(prod)) or re.fullmatch(r"[\d,().\-\s]+", prod):
            continue
        if TOTAL_ROW.match(norm(seg)):
            continue
        key = (seg, typ, prod)
        if key in seen:  # 펼친 ROWSPAN으로 같은 품목이 여러 행에 반복됨 (수출/내수 등)
            continue
        seen.add(key)
        rows.append({"segment": seg, "sales_type": typ, "product_text": prod, "header": " | ".join(grid[hdr_i])})
    return rows


def main() -> None:
    sample = pd.read_csv(path("interim") / "firm_sample.csv", dtype=str)
    sample = sample[sample.include == "True"]
    prods, tables_dump, status = [], [], []
    for _, f in sample.iterrows():
        reps = annual_reports(f.corp_code)
        if reps.empty:
            status.append({"stock_code": f.stock_code, "name": f["name"], "fy": None, "rcept_no": None,
                           "rcept_dt": None, "n_tables": 0, "n_products": 0, "state": "사업보고서 없음"})
        for _, rep in reps.iterrows():
            soup = main_document(fetch_document(rep.rcept_no), rep.rcept_no)
            tabs = sales_tables(soup)
            n_before = len(prods)
            for t in tabs:
                tables_dump.append({"stock_code": f.stock_code, "name": f["name"], "fy": int(rep.fy),
                                    "rcept_no": rep.rcept_no, **t})
                for p in extract_products(t["grid"]):
                    prods.append({"stock_code": f.stock_code, "corp_code": f.corp_code, "name": f["name"],
                                  "fy": int(rep.fy), "rcept_no": rep.rcept_no, "section": t["section"],
                                  "table_idx": t["table_idx"], **p})
            n = len(prods) - n_before
            state = "추출" if n else ("매출 절 없음(구양식, 미처리)" if not tabs else "매출 절 있으나 품목 열 못 찾음")
            status.append({"stock_code": f.stock_code, "name": f["name"], "fy": int(rep.fy), "rcept_no": rep.rcept_no,
                           "rcept_dt": rep.rcept_dt, "n_tables": len(tabs), "n_products": n, "state": state})
    out = path("interim")
    pd.DataFrame(prods).to_csv(out / "dart_sales_products.csv", index=False, encoding="utf-8-sig")
    (out / "dart_sales_tables.json").write_text(json.dumps(tables_dump, ensure_ascii=False), encoding="utf-8")
    st = pd.DataFrame(status)
    st.to_csv(out / "dart_sales_reports.csv", index=False, encoding="utf-8-sig")
    print(st.groupby(["fy", "state"]).size().to_string())
    print(f"품목 행 {len(prods)}개 → data/interim/dart_sales_products.csv")


if __name__ == "__main__":
    main()
