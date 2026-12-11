"""H2 노출도 (b) 준비: 사업보고서 품목 묶음 → 위판 어종 매핑 표 '초안'.

입력: data/interim/dart_sales_products.csv (python -m src.01_collect.dart_sales, FY2021 사업보고서)
      위판 어종명 목록: 포털 2019 위판장별어종별집계 파일(발견 표본)의 수산물표준코드·수산물표준코드명
원칙 (추측 금지):
  - wipan_name_candidates: 위판 어종명이 품목 원문에 글자 그대로 들어 있는 경우만 적는다 (후보일 뿐, 확정 아님).
  - seafood: 원문에 수산 단어만 있으면 Y, 비수산 단어만 있으면 N, 둘 다 있거나 둘 다 없으면 '확인필요'.
  - origin_hint: 부문·매출유형·품목 원문에 '원양' / '수입상품·수입산·수입품' / 'OEM'이 있을 때만 적는다.
  - 연구자 규칙 (2026-12-10): '참치'는 위판의 다랑어류(어종명에 '다랑어'가 든 코드 전체)에 연결하고 origin_hint에 '원양'.
    참치 외에 다른 수산 단어가 없는 행만 mapped_species='다랑어류'로 채우고, 섞인 행은 후보에만 넣는다.
  - mapped_species, coastal_exposure: 그 밖에는 연구자가 채운다. 비수산(N) 행만 coastal_exposure=N, 나머지는 '확인필요'.
산출: data/interim/product_species_map.csv (이미 있으면 덮어쓰지 않고 *_new.csv 로 쓴다).
      연구자 확정본은 inputs/product_species_map_final.csv (git 관리, 코드는 읽기만 함).

실행: python -m src.00_audit.product_species_map_draft
"""
from __future__ import annotations

import glob
import io
import re
import zipfile

import pandas as pd

from src.common import ROOT, path

SEAFOOD = r"수산|어획|참치|명태|대구|오징어|청어|어묵|맛살|연제품|횟감|활어|선어|연승|선망|트롤|김$|김,|김 |^김|통조림|캔"
NON_SEAFOOD = (r"골프|입장|임대|용역|축산|생돈|육계|도축|지육|육가공|햄|소시지|축육|식용유|대두박|배합사료|사료|장류|소스|"
               r"스테인레스|철강|채소|과일|빵가루|물류|보관|수배송|시설이용|수수료|선용품|부동산|냉장보관|유부$")


def wipan_species() -> pd.DataFrame:
    """발견 표본(2019) 위판 집계 파일에서 (코드, 어종명) 목록. 통계는 내지 않는다."""
    zips = sorted(glob.glob(str(path("raw") / "fisheries" / "15102794" / "portal" / "2019*.zip")))
    if not zips:
        raise SystemExit("2019 위판 집계 파일 없음: python -m src.01_collect.fisheries --dataset agg --files 20191231")
    frames = []
    with zipfile.ZipFile(zips[0]) as z:
        for info in z.infolist():
            frames.append(pd.read_csv(io.BytesIO(z.read(info)), dtype=str, encoding="cp949",
                                      usecols=["수산물표준코드", "수산물표준코드명"]).drop_duplicates())
    sp = pd.concat(frames).drop_duplicates()
    sp["norm"] = sp["수산물표준코드명"].str.replace(r"\s+", "", regex=True)
    return sp


# 참치 행에서 참치가 유일한 수산 단어인지 볼 때 지우는 수식어 (원문에 붙어 쓰이는 형태)
TUNA_FILLERS = r"참치|횟감용|연승|통조림|캔|외|등|류|[\s,.()]"


def flag(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text))


def main() -> None:
    prods = pd.read_csv(path("interim") / "dart_sales_products.csv", dtype=str).fillna("")
    sp = wipan_species()
    names = sp.groupby("norm")["수산물표준코드"].apply(lambda s: "/".join(sorted(set(s)))).to_dict()
    tuna = sorted(n for n in names if "다랑어" in n)

    rows = []
    for _, p in prods.drop_duplicates(["stock_code", "segment", "sales_type", "product_text"]).iterrows():
        text = p.product_text
        ntext = re.sub(r"\s+", "", text)
        ctx = f"{p.segment} {p.sales_type}"
        is_sea, is_non = flag(SEAFOOD, text), flag(NON_SEAFOOD, ntext)
        seafood = "Y" if is_sea and not is_non else ("N" if is_non and not is_sea else "확인필요")
        hits = sorted({n for n in names if len(n) >= 1 and n in ntext}, key=len, reverse=True)
        # '수입'은 수입(收入: 임대수입·입장수입)과 겹치므로 수입상품/수입산/수입품 형태만 원산지로 본다
        origin = "|".join(h for h, pat in [("원양", r"원양"), ("수입", r"수입\s*(상품|산|품)"), ("OEM", r"OEM")]
                          if re.search(pat, ctx + " " + text))
        mapped = "" if seafood == "N" else "확인필요"
        status = "초안-비수산" if seafood == "N" else "확인필요"
        note = ""
        if "참치" in ntext:  # 연구자 규칙: 참치 → 다랑어류, 원양 표시
            hits = hits + [t for t in tuna if t not in hits]
            origin = "|".join(dict.fromkeys(([origin] if origin else []) + ["원양"]))
            rest = re.sub(TUNA_FILLERS, "", ntext)
            if not flag(SEAFOOD, rest):
                mapped, status = "다랑어류", "규칙적용(참치→다랑어류, 원양)"
                note = "원문에 '외'/'등' 포함 — 다른 품목 섞임 가능" if re.search(r"외|등", ntext) else ""
            else:
                note = "참치와 다른 수산물이 섞인 묶음 — 참치 부분만 다랑어류(원양)"
        rows.append({
            "stock_code": p.stock_code, "name": p["name"], "fy": p.fy, "rcept_no": p.rcept_no,
            "segment": p.segment, "sales_type": p.sales_type, "product_text": text,
            "seafood": seafood, "origin_hint": origin,
            "wipan_name_candidates": "|".join(hits),
            "wipan_code_candidates": "|".join(names[h] for h in hits),
            "mapped_species": mapped,
            "coastal_exposure": "N" if seafood == "N" else "확인필요",
            "status": status,
            "note": note,
        })
    out = path("interim") / "product_species_map.csv"
    if out.exists():
        out = out.with_name("product_species_map_new.csv")
        print("기존 product_species_map.csv 가 있어 덮어쓰지 않고 product_species_map_new.csv 로 씀")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(df)}행 → {out.relative_to(ROOT)} | seafood {df.seafood.value_counts().to_dict()} | "
          f"위판 어종명 후보 있는 행 {int((df.wipan_name_candidates != '').sum())} | 위판 어종명 {len(names)}개 대조")


if __name__ == "__main__":
    main()
