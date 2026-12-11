"""TASK_01-4: 사업보고서 '매출 및 수주상황'에 품목별 매출이 공시되는지 샘플 기업으로 확인.

확인 표본 잠금을 지키기 위해 FY2021 사업보고서(2022년 제출, 내용은 2021년 이전)만 본다.
원문 zip은 data/raw/dart/document/에 저장하고, 매출 절의 표를 output 없이 콘솔로만 요약한다.

실행: python -m src.00_audit.dart_sales_sample
"""
from __future__ import annotations

import importlib
import io
import json
import re
import zipfile

from bs4 import BeautifulSoup

from src.common import path

firms = importlib.import_module("src.01_collect.firms")

# 샘플: tier A에서 업종(어로어업 / 수산물 가공)과 본사 소재지(부산 / 서울)가 겹치지 않게 고름
SAMPLES = {"00124799": "사조산업", "00161860": "한성기업", "00118044": "동원수산"}
FY_FILING = ("20220101", "20221231")  # FY2021 사업보고서 제출 기간


def find_annual_report(corp_code: str) -> dict:
    j = firms.dart_get("list.json", corp_code=corp_code, bgn_de=FY_FILING[0], end_de=FY_FILING[1],
                       pblntf_detail_ty="A001", page_count=100).json()
    reps = [x for x in j.get("list", []) if "사업보고서" in x["report_nm"] and "2021.12" in x["report_nm"]]
    if not reps:
        raise RuntimeError(f"{corp_code}: FY2021 사업보고서 없음 ({j.get('status')} {j.get('message')})")
    return sorted(reps, key=lambda x: x["rcept_no"])[-1]  # 정정 보고서가 있으면 최신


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


def sales_section(zbytes: bytes, rcept_no: str):
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        name = f"{rcept_no}.xml"  # 본문. {rcept_no}_00xxx.xml 은 감사보고서 등 첨부
        raw = z.read(name)
    # 선언은 utf-8이어도 실제는 cp949인 원문이 있다 → utf-8 엄격 디코딩 실패 시 cp949
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp949", errors="replace")
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)
    soup = BeautifulSoup(text, "xml")  # DART 원문은 대문자 태그 XML (TITLE, TABLE, TR, TD/TH/TE/TU)
    titles = [t for t in soup.find_all("TITLE") if re.search(r"매출", t.get_text())]
    out = []
    for t in titles:
        sec = t.parent
        tables = []
        for tb in sec.find_all("TABLE"):
            rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["TD", "TH", "TE", "TU"])] for tr in tb.find_all("TR")]
            rows = [r for r in rows if any(r)]
            if rows:
                tables.append(rows)
        out.append({"title": t.get_text(strip=True), "n_tables": len(tables), "tables": tables})
    return out


def main() -> None:
    for cc, nm in SAMPLES.items():
        rep = find_annual_report(cc)
        z = fetch_document(rep["rcept_no"])
        secs = sales_section(z, rep["rcept_no"])
        print(f"\n===== {nm} ({cc}) {rep['report_nm']} rcept_no={rep['rcept_no']} 제출일={rep['rcept_dt']}")
        for s in secs:
            print(f"--- [{s['title']}] 표 {s['n_tables']}개")
            for i, tb in enumerate(s["tables"][:3]):
                print(f"  표{i + 1} ({len(tb)}행):")
                for row in tb[:14]:
                    print("   | " + " | ".join(c[:22] for c in row[:9]))


if __name__ == "__main__":
    main()
