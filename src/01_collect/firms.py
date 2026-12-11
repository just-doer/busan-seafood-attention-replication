"""01_collect: 상장 수산·수산가공 기업 후보 목록 (KRX KIND 상장법인목록 + OpenDART).

1) KRX KIND 상장법인목록(업종·주요제품·지역) 원문 저장 → data/raw/krx/
2) OpenDART corpCode.xml (corp_code ↔ stock_code) 원문 저장 → data/raw/dart/
3) 후보 추출
   - tier A: KRX 업종명에 '어업' 또는 '수산'이 들어간 기업
   - tier B: 업종은 다르지만 주요제품에 수산 관련 단어가 있는 기업 (사람 검토용)
   - tier D: 분석 기간 중 상장폐지된 기업(KIND 상장폐지 현황) 중 DART 업종코드가 031·032·102로 시작하는 기업
4) 후보별 OpenDART 기업개황(company.json): 표준산업분류코드, 본사 주소 → 원문 저장
산출: data/interim/firm_candidates.csv

실행: python -m src.01_collect.firms
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from datetime import datetime
from xml.etree import ElementTree as ET

import pandas as pd
import requests

from src.common import get_secret, load_config, log_api_call, path

KIND_URL = "https://kind.krx.co.kr/corpgeneral/corpList.do"
DART = "https://opendart.fss.or.kr/api"
UA = {"User-Agent": "Mozilla/5.0 (research-data-collector)"}

TIER_A_INDUSTRY = r"어업|수산"
TIER_B_PRODUCT = r"수산|어묵|참치|어류|맛살|명란|해산물|연육|원양|활어|생선|냉동어|새우|오징어|굴비|멸치"
# 표준산업분류(KSIC) 접두어: tier A 기업들의 DART induty_code에서 실제로 관찰된 031(어로어업)·102(수산물 가공) + 032(양식어업)
FISHERY_KSIC_PREFIX = r"^(031|032|102)"


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d")


def raw(sub: str):
    d = path("raw") / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- KRX KIND ----------

def fetch_kind_list() -> pd.DataFrame:
    params = {"method": "download", "searchType": "13"}
    r = requests.get(KIND_URL, params=params, headers=UA, timeout=60)
    log_api_call("krx-kind", r.url, r.status_code)
    r.raise_for_status()
    out = raw("krx") / f"kind_corplist_{_stamp()}.html"
    if not out.exists():
        out.write_bytes(r.content)
    html = r.content.decode("cp949", errors="replace")
    df = pd.read_html(io.StringIO(html), header=0, converters={"종목코드": str})[0]
    df["종목코드"] = df["종목코드"].str.zfill(6)
    return df


def fetch_kind_delisted(from_date: str, to_date: str) -> pd.DataFrame:
    """KIND 상장폐지 현황 (기간 내 폐지 기업). 현재 상장사 목록의 생존편향 점검용."""
    url = "https://kind.krx.co.kr/investwarn/delcompany.do"
    data = {"method": "searchDelCompanySub", "forward": "delcompany_down", "currentPageSize": "3000",
            "pageIndex": "1", "marketType": "", "searchCorpName": "", "fromDate": from_date, "toDate": to_date}
    r = requests.post(url, data=data, headers=UA, timeout=60)
    log_api_call("krx-kind-delisted", url, r.status_code, form={k: v for k, v in data.items() if v})
    r.raise_for_status()
    out = raw("krx") / f"kind_delisted_{from_date}_{to_date}_{_stamp()}.html"
    if not out.exists():
        out.write_bytes(r.content)
    html = r.content.decode("cp949", errors="replace")
    return pd.read_html(io.StringIO(html), header=0, converters={"종목코드": str})[0]


# ---------- OpenDART ----------

def dart_get(endpoint: str, retries: int = 4, **params) -> requests.Response:
    url = f"{DART}/{endpoint}"
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params={"crtfc_key": get_secret("OPENDART_KEY"), **params}, headers=UA, timeout=60)
        except (requests.Timeout, requests.ConnectionError) as e:
            log_api_call("opendart", url, None, note=type(e).__name__, endpoint=endpoint, attempt=attempt, **params)
            time.sleep(5 * attempt)
            continue
        log_api_call("opendart", r.url, r.status_code, endpoint=endpoint, attempt=attempt)
        if r.status_code < 500:
            r.raise_for_status()
            time.sleep(0.2)
            return r
        time.sleep(5 * attempt)
    raise RuntimeError(f"OpenDART {endpoint} {params} 재시도 {retries}회 실패")


def fetch_corp_codes() -> pd.DataFrame:
    r = dart_get("corpCode.xml")
    if r.content[:2] != b"PK":  # 오류는 XML/JSON 본문으로 온다
        raise RuntimeError(f"corpCode.xml 오류 응답: {r.text[:200]}")
    out = raw("dart") / f"corpCode_{_stamp()}.zip"
    if not out.exists():
        out.write_bytes(r.content)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        root = ET.fromstring(z.read(z.namelist()[0]))
    rows = [{c.tag: (c.text or "").strip() for c in el} for el in root.iter("list")]
    return pd.DataFrame(rows)


def fetch_company(corp_code: str) -> dict:
    """기업개황. 같은 날 받은 원문이 있으면 다시 호출하지 않는다."""
    d = raw("dart") / "company"
    d.mkdir(exist_ok=True)
    out = d / f"{corp_code}_{_stamp()}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    j = dart_get("company.json", corp_code=corp_code).json()
    out.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    return j


def main() -> None:
    kind = fetch_kind_list()
    print(f"KIND 상장법인: {len(kind)}개, 열={list(kind.columns)}")
    corp = fetch_corp_codes()
    listed = corp[corp["stock_code"].str.len() == 6]
    print(f"DART corpCode: 전체 {len(corp)}개, 종목코드 보유 {len(listed)}개")

    a = kind[kind["업종"].fillna("").str.contains(TIER_A_INDUSTRY)].assign(tier="A")
    b = kind[~kind.index.isin(a.index) & kind["주요제품"].fillna("").str.contains(TIER_B_PRODUCT)].assign(tier="B")
    cand = pd.concat([a, b]).merge(listed[["stock_code", "corp_code", "corp_name"]], left_on="종목코드", right_on="stock_code", how="left")
    cand = cand.merge(company_info(cand["corp_code"].dropna()), on="corp_code", how="left")

    # tier D: 기간 중 상장폐지 기업 가운데 DART 업종코드가 수산 업종인 기업 (생존편향 보정)
    cfg = load_config()["period"]
    dl = fetch_kind_delisted(cfg["start"], cfg["end"])
    dl["종목코드"] = dl["종목코드"].astype(str).str.zfill(6)
    dl = dl.merge(listed[["stock_code", "corp_code", "corp_name"]], left_on="종목코드", right_on="stock_code", how="left")
    print(f"KIND 상장폐지 {cfg['start']}~{cfg['end']}: {len(dl)}개, corp_code 연결 {dl.corp_code.notna().sum()}개")
    dl = dl.merge(company_info(dl["corp_code"].dropna()), on="corp_code", how="left")
    d = dl[dl["induty_code"].fillna("").str.match(FISHERY_KSIC_PREFIX)].assign(tier="D")

    cand = pd.concat([cand, d], ignore_index=True)
    out = path("interim") / "firm_candidates.csv"
    cand.to_csv(out, index=False, encoding="utf-8-sig")
    counts = cand.tier.value_counts().to_dict()
    print(f"후보 {len(cand)}개 {counts} → {out}")


def company_info(corp_codes) -> pd.DataFrame:
    info = []
    for cc in corp_codes:
        j = fetch_company(cc)
        info.append({"corp_code": cc, "dart_status": j.get("status"), "induty_code": j.get("induty_code"),
                     "adres": j.get("adres"), "corp_cls": j.get("corp_cls"), "est_dt": j.get("est_dt")})
    return pd.DataFrame(info, columns=["corp_code", "dart_status", "induty_code", "adres", "corp_cls", "est_dt"])


if __name__ == "__main__":
    main()
