"""R2. 2023년 정부 수산물 비축·수매 자료 (사후 탐색 분석, 가능한 만큼만).

1) 해양수산부 보도자료 게시판(제목 검색)과 정책브리핑(korea.kr) 보도자료에서 2023-01-01~2023-12-31 '비축'·'수매' 자료를 찾는다.
   상세 본문(게시판 본문, hwpx 첨부 본문)에서 '비축'·'수매'가 든 줄 가운데 '톤' 물량이 같이 적힌 줄만 뽑는다.
   원자료는 data/raw/mof_press/, data/raw/korea_kr/ 에 받은 그대로 저장한다 (06 trust_signals 받기 함수 재사용, 덮어쓰지 않음).
   → results/revision/R2a_stockpile_candidates.csv (문서 목록), R2b_stockpile_lines.csv (물량이 적힌 줄 원문)
2) 날짜·품종·물량이 본문에서 확인된 품종(R2_SPECIES, 아래에 원문 근거와 함께 적음)을 주표본에서 빼고 H4 주모형을 다시 추정.
   품종 이름을 주표본 어종명과 '정확히 같은 이름'으로만 대응한다 (추측 매핑 없음). 대응이 안 되면 '확인 불가'.
   → results/revision/R2c_H4_excl_stockpile.csv
실행: python -m src.09_revision.r2_gov_stockpile [--offline]
"""
from __future__ import annotations

import argparse
import importlib
import re

import pandas as pd

rv = importlib.import_module("src.09_revision.common")
ts = importlib.import_module("src.06_confirm.trust_signals")
c = rv.c
P0, P1 = "2023-01-01", "2023-12-31"
QUERIES = ["비축", "수매"]


def mof_search(q: str) -> pd.DataFrame:
    b = ts.T["mof_board"]
    rows, page = [], 1
    while page <= 20:
        params = {"menuSeq": b["menuSeq"], "bbsSeq": b["bbsSeq"], "searchSelect": "title", "searchValue": q,
                  "searchStartDate": P0, "searchEndDate": P1, "paginationInfo.currentPageNo": page, "recordCountPerPage": 100}
        t = ts._text(ts._get(f"{ts.MOF}/doc/ko/selectDocList.do", params,
                             ts.RAW_MOF / "list" / f"rev2023_title_{q}_p{page:02d}.html", "mof_press_list"))
        total = int(re.search(r"총\s*<span>(\d+)</span>", t).group(1))
        got = re.findall(r"fn_selectDoc\('(\d+)'\)\" title=\"\[게시글 바로가기\] ([^\"]*)\"", t)
        rows += [{"source": "mof", "query": q, "id": d, "list_title": x.strip()} for d, x in got]
        if not got or len(rows) >= total:
            break
        page += 1
    return pd.DataFrame(rows)


def kr_search(q: str) -> pd.DataFrame:
    rows, page = [], 1
    while page <= 20:
        params = {"srchWord": q, "startDate": P0, "endDate": P1, "period": "direct", "pageIndex": page}
        t = ts._text(ts._get(f"{ts.KR}/briefing/pressReleaseList.do", params,
                             ts.RAW_KR / "list" / f"rev2023_{q}_p{page:02d}.html", "korea_kr_list"))
        items = re.findall(r'pressReleaseView\.do\?newsId=(\d+)[^"]*">(.*?)</a>', t, re.S)
        if not items:
            break
        for nid, blk in items:
            s = ts._strip(blk).replace("\n", " ")
            rows.append({"source": "korea_kr", "query": q, "id": nid, "list_title": s})
        page += 1
    return pd.DataFrame(rows)


_hwpx = ts.hwpx_text


def _safe_hwpx(f):
    """hwpx가 zip이 아니면(서버가 다른 내용을 준 경우) 첨부 본문 없이 진행한다."""
    try:
        return _hwpx(f)
    except Exception as e:  # noqa: BLE001
        print(f"   첨부 본문 읽기 실패 {f.name}: {type(e).__name__} → 게시 본문만 사용")
        return ""


ts.hwpx_text = _safe_hwpx
TON = re.compile(r"\d[\d,.]*\s*(?:천|만)?\s*톤")
KEY = re.compile(r"비축|수매")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--h4", action="store_true")
    ts.OFFLINE = ap.parse_args().offline
    lst = pd.concat([mof_search(q) for q in QUERIES] + [kr_search(q) for q in QUERIES], ignore_index=True)
    lst = lst[lst.list_title.str.contains("수산|해양수산|어업|어민|수산물|해수부|고등어|오징어|명태|갈치|조기|멸치|김", regex=True)
              | (lst.source == "mof")]
    docs, lines = [], []
    for (src, i), g in lst.groupby(["source", "id"], sort=False):
        if src == "mof":
            d = ts.mof_doc(i)
            _, _, att = ts.mof_attachment(i, d["files"])
            date, title, link, text = d["board_date"], d["title"], d["link"], d["body"] + "\n" + att
        else:
            d = ts.kr_view(i)
            if "해양수산부" not in d["body"][:3000] and "해양수산부" not in d["title"] and "수산" not in d["title"]:
                continue
            date, title, link, text = d["kr_pub_date"], d["title"], d["link"], d["body"] + "\n" + d["attach_text"]
        if not (pd.Timestamp(P0).date() <= date <= pd.Timestamp(P1).date()):
            continue
        hit = [ln.strip() for ln in text.splitlines() if KEY.search(ln) and TON.search(ln)]
        docs.append({"source": src, "id": i, "date": date, "title": title, "url": link, "queries": ";".join(g["query"]),
                     "n_lines_with_tonnage": len(hit)})
        lines += [{"source": src, "id": i, "date": date, "title": title, "url": link, "line": h[:400]} for h in hit]
    D = pd.DataFrame(docs).drop_duplicates(["title", "date"]).sort_values("date")
    L = pd.DataFrame(lines).drop_duplicates(["title", "line"])
    rv.save(D, "R2a_stockpile_candidates")
    rv.save(L, "R2b_stockpile_lines")
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    print(D[["source", "date", "title", "n_lines_with_tonnage"]].to_string(index=False))
    print(f"\n물량이 적힌 줄 {len(L)}개")


if __name__ == "__main__":
    if "--h4" not in __import__("sys").argv:
        main()


# ---------------------------------------------------------------- 2) 비축 품종 제외 H4 (python -m src.09_revision.r2_gov_stockpile --h4)
# 근거: 해수부 2023-08-31 '추석 명절 물가 안정을 위해 정부 비축수산물 11,500톤 방출한다' (명태 8,000톤, 오징어 2,000톤,
#       고등어 467톤, 갈치 632톤; 9/4~9/27), 2023-10-23 '정부 비축 명태와 오징어 신속 공급' (명태 3,000톤, 오징어 500톤).
# 주표본 어종명과 정확히 같은 이름: 고등어(610802)만. 명태는 주표본에 없음. 오징어→살오징어, 갈치→갈치류 대응은 확인 불가 → 넓은 정의로 따로 보고.
EXCL = {"exact name only (고등어)": ["610802"],
        "broad, mapping unverified (고등어+살오징어+갈치류)": ["610802", "640501", "610300"]}


def h4_excl() -> None:
    a, sd = c.attention_both()
    x = rv.price_x(a, sd)
    rows = rv.h4_rows(x, "main (all 116 series)")
    for lab, codes in EXCL.items():
        rows += rv.h4_rows(x[~x.species_code.astype(str).isin(codes)], f"excluding {lab}")
    d = pd.DataFrame(rows)
    rv.save(d, "R2c_H4_excl_stockpile")
    print(d[["model", "attention", "sum_beta", "ci90_lo", "ci90_hi", "tost_pass_0.005", "n_series"]].to_string(index=False))


if __name__ == "__main__" and "--h4" in __import__("sys").argv:
    h4_excl()
