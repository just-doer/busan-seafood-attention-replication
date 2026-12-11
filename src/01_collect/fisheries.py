"""01_collect: 해양수산부 위판 데이터 수집 (data.go.kr 15102791 일자별위탁판매현황, 15102794 위판장별어종별위탁판매집계).

두 데이터셋은 data.go.kr '파일데이터'(CSV, 월간 갱신)다. 받는 경로는 두 가지:

1) portal (기본, 로그인·키 불필요): 포털 '주기성 과거 데이터' 목록의 파일을 포털 다운로드 절차로 받는다.
   2013–2021은 연 단위 zip(안에 월별 CSV 12개, cp949), 2022-01부터는 월 단위 CSV.
   원본 그대로 data/raw/fisheries/<pk>/portal/<파일기준일자>.<zip|csv> 로 저장한다.
   다운로드 한도에서 CAPTCHA를 요구하면 우회하지 않고 멈춘다.
2) api (DATA_GO_KR_KEY 필요): 자동변환 API(api.odcloud.kr). 2022-01 이후 월별 버전만 있다.
   data/raw/fisheries/<pk>/<yyyymm>.parquet (문자열 그대로)

원자료 불변: 이미 있는 파일은 덮어쓰지 않는다.

실행 예:
  python -m src.01_collect.fisheries --list                          # 포털·API 버전 목록만 저장
  python -m src.01_collect.fisheries --dataset agg --files 20191231  # 포털에서 특정 파일
  python -m src.01_collect.fisheries                                 # 포털, config 기간(2019–2025) 전체
"""
from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from urllib.parse import unquote

import pandas as pd
import requests

from src.common import get_secret, load_config, log_api_call, path

DATASETS = {"daily": "15102791", "agg": "15102794"}
SWAGGER_URL = "https://infuser.odcloud.kr/oas/docs?namespace={pk}/v1"
API_BASE = "https://api.odcloud.kr/api"
PER_PAGE = 5000
UA = {"User-Agent": "research-data-collector/0.1"}


def raw_dir(pk: str):
    d = path("raw") / "fisheries" / pk
    d.mkdir(parents=True, exist_ok=True)
    return d


def wipan_dir(pk: str):
    """포털 파일데이터 원본 저장 위치 (TASK_02): data/raw/wipan/<pk>/<파일기준일자>.<zip|csv>"""
    d = path("raw") / "wipan" / pk
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_versions(pk: str) -> pd.DataFrame:
    """swagger에서 월별 버전(엔드포인트) 목록을 읽는다. swagger 원문도 raw에 저장."""
    url = SWAGGER_URL.format(pk=pk)
    r = requests.get(url, headers=UA, timeout=60)
    log_api_call("odcloud-swagger", url, r.status_code)
    r.raise_for_status()
    spec = r.json()
    rows = []
    for p, ops in spec["paths"].items():
        title = ops["get"]["summary"]
        m = re.search(r"_(\d{8})$", title)
        rows.append({"pk": pk, "endpoint": p, "title": title, "file_date": m.group(1) if m else None})
    df = pd.DataFrame(rows).sort_values("file_date").reset_index(drop=True)
    df["yyyymm"] = df["file_date"].str[:6]
    stamp = pd.Timestamp.now().strftime("%Y%m%d")
    with open(raw_dir(pk) / f"_swagger_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False)
    df.to_csv(raw_dir(pk) / f"_versions_{stamp}.csv", index=False, encoding="utf-8-sig")
    return df


PORTAL = "https://www.data.go.kr"


def current_detail_pk_of(pk: str) -> str:
    """데이터셋 상세 페이지에서 현재(최신) 파일의 uddi를 읽는다."""
    url = f"{PORTAL}/data/{pk}/fileData.do"
    r = requests.get(url, headers=UA, timeout=60)
    log_api_call("datagokr-portal-page", url, r.status_code, pk=pk)
    r.raise_for_status()
    m = re.search(r'name="publicDataDetailPk"\s+value="(uddi:[0-9a-f-]+)"', r.text)
    if not m:
        raise RuntimeError(f"{pk}: 상세 페이지에서 publicDataDetailPk를 찾지 못함")
    return m.group(1)


def list_portal_versions(pk: str, current_detail_pk: str | None = None) -> pd.DataFrame:
    """포털 '주기성 과거 데이터' 목록 (로그인 불필요). 각 과거 파일의 uddi·이력번호·등록일.
    최신 파일(현재 게시본)은 이 목록에 없다. 연구 기간(2019–2025)은 모두 과거 파일에 들어 있다."""
    current_detail_pk = current_detail_pk or current_detail_pk_of(pk)
    url = f"{PORTAL}/tcs/dss/selectHistAndCsvData.do"
    r = requests.post(url, data={"publicDataPk": pk, "publicDataDetailPk": current_detail_pk}, headers=UA, timeout=60)
    log_api_call("datagokr-portal-hist", url, r.status_code, pk=pk)
    r.raise_for_status()
    stamp = pd.Timestamp.now().strftime("%Y%m%d")
    (raw_dir(pk) / f"_portal_history_{stamp}.html").write_bytes(r.content)
    html = r.content.decode("utf-8", errors="replace")
    rows = re.findall(
        r'data-public-pk="(uddi:[0-9a-f-]+)"\s*data-public-detail-sn="(\d+)">\s*([^<]+?)\s*</a>\s*</td>\s*<td>([\d-]+)</td>', html)
    df = pd.DataFrame(rows, columns=["uddi", "hist_sn", "title", "registered"])
    df["file_date"] = df["title"].str.extract(r"_(\d{8})$")[0]
    df["kind"] = df["file_date"].str[4:].map(lambda s: "annual" if s == "1231" else "monthly")
    # 2022년 이후 1231 파일은 12월 월간 파일이다 (2022-01부터 월간). 연간 여부는 등록 순서로 다시 판정
    df.loc[df["file_date"] >= "20220101", "kind"] = "monthly"
    df = df.sort_values("file_date").reset_index(drop=True)
    df.to_csv(raw_dir(pk) / f"_portal_history_{stamp}.csv", index=False, encoding="utf-8-sig")
    return df


def portal_file_meta(pk: str, detail_pk: str) -> dict:
    """포털 다운로드 메타데이터(atchFileId, 원본 파일명, 행 수 등). 파일은 받지 않는다."""
    url = f"{PORTAL}/tcs/dss/selectFileDataDownload.do"
    data = {"publicDataDetailPk": detail_pk, "publicDataPk": pk, "atchFileId": "", "fileDetailSn": "1",
            "publicDataTyCode": "PR0051"}
    r = requests.post(url, data=data, headers=UA, timeout=60)
    log_api_call("datagokr-portal-meta", url, r.status_code, pk=pk, detail_pk=detail_pk)
    r.raise_for_status()
    j = r.json()
    info = j.get("dataSetFileDetailInfo") or {}
    return {"status": j.get("status"), "atchFileId": j.get("atchFileId"), "fileDetailSn": j.get("fileDetailSn"),
            "orginlFileNm": info.get("orginlFileNm"), "dataNm": info.get("dataNm"), "atchFileCo": info.get("atchFileCo"),
            "atchFileExtsn": info.get("atchFileExtsn"), "registDt": info.get("registDt")}


def portal_popup_args(pk: str, detail_pk: str) -> tuple[str, str, str]:
    """과거 파일 상세 팝업에서 (첨부파일 ID, 파일 순번, 확장자)를 읽는다. 파일은 받지 않는다."""
    url = f"{PORTAL}/tcs/dss/selectDpkDetailInfo.do"
    r = requests.post(url, data={"publicDataDetailPk": detail_pk, "publicDataHistSn": "1"}, headers=UA, timeout=60)
    log_api_call("datagokr-portal-popup", url, r.status_code, pk=pk, detail_pk=detail_pk)
    r.raise_for_status()
    m = re.search(r"fn_fileDataDown\('(\d+)',\s*'(uddi:[0-9a-f-]+)',\s*'(FILE_\d+)',\s*'(\d+)',\s*'([^']*)'\)", r.text)
    if not m:
        raise RuntimeError(f"{pk} {detail_pk}: 팝업에서 다운로드 인자를 찾지 못함")
    return m.group(3), m.group(4), (m.group(5) or "bin").lower()


def portal_download(pk: str, detail_pk: str, file_date: str) -> dict:
    """포털 파일데이터를 로그인 없이 내려받는다 (포털 버튼과 같은 절차).
    1) 상세 팝업에서 첨부파일 ID·확장자 확인 2) 다운로드 한도 확인(check-limit) 3) fileDownload
    한도 확인에서 CAPTCHA를 요구하면 우회하지 않고 예외로 멈춘다. 이미 받은 파일은 다시 받지 않는다."""
    out_dir = wipan_dir(pk)
    existing = list(out_dir.glob(f"{file_date}.*"))
    if existing:
        return {"pk": pk, "file_date": file_date, "path": str(existing[0]), "bytes": existing[0].stat().st_size, "status": "exists"}

    atch_id, sn, ext = portal_popup_args(pk, detail_pk)

    url = f"{PORTAL}/cmm/cmm/check-limit.json"
    r = requests.post(url, data={"atchFileId": atch_id, "fileDetailSn": sn}, headers=UA, timeout=60)
    log_api_call("datagokr-portal-limit", url, r.status_code, atchFileId=atch_id, note=r.text[:200])
    if r.status_code == 403 or (r.ok and r.json().get("needCaptcha")):
        raise RuntimeError("포털 다운로드 한도 도달: CAPTCHA 요구 → 자동 다운로드 중단 (사람이 직접 받아야 함)")
    r.raise_for_status()

    url = f"{PORTAL}/cmm/cmm/fileDownload.do"
    params = {"atchFileId": atch_id, "fileDetailSn": sn, "dataNm": file_date}
    out = out_dir / f"{file_date}.{ext}"
    tmp = out.with_suffix(out.suffix + ".tmp")
    with requests.get(url, params=params, headers=UA, timeout=600, stream=True) as r:
        log_api_call("datagokr-portal-file", r.url, r.status_code, content_type=r.headers.get("Content-Type"),
                     disposition=r.headers.get("Content-Disposition", "")[:200])
        r.raise_for_status()
        if "text/html" in (r.headers.get("Content-Type") or ""):
            raise RuntimeError("포털이 파일 대신 HTML을 돌려줌 (차단·오류 페이지 가능) → 자동 다운로드 중단")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if ext == "zip":
        try:
            with zipfile.ZipFile(tmp) as z:
                bad = z.testzip()
        except zipfile.BadZipFile as e:
            tmp.unlink()
            raise RuntimeError(f"{file_date}: 받은 파일이 zip이 아님 → 중단") from e
        if bad:
            tmp.unlink()
            raise RuntimeError(f"{file_date}: zip 손상 ({bad}) → 중단")
    tmp.rename(out)
    return {"pk": pk, "file_date": file_date, "path": str(out), "bytes": out.stat().st_size, "status": "downloaded",
            "atchFileId": atch_id}


def _service_key() -> str:
    # 포털 '인코딩' 키를 넣었어도 requests가 다시 인코딩하지 않도록 디코딩해서 쓴다.
    return unquote(get_secret("DATA_GO_KR_KEY"))


def fetch_page(endpoint: str, page: int, per_page: int = PER_PAGE, retries: int = 3) -> dict:
    url = f"{API_BASE}{endpoint}"
    params = {"page": page, "perPage": per_page, "returnType": "JSON", "serviceKey": _service_key()}
    for attempt in range(1, retries + 1):
        r = requests.get(url, params=params, headers=UA, timeout=120)
        log_api_call("odcloud", r.url, r.status_code, note="" if r.ok else r.text[:300], page=page, attempt=attempt)
        if r.ok:
            return r.json()
        if r.status_code in (401, 403):
            raise RuntimeError(f"인증 실패 {r.status_code}: 이 키로 해당 데이터셋 활용신청이 되어 있는지 확인 필요")
        time.sleep(2 * attempt)
    r.raise_for_status()
    return {}


def fetch_version(pk: str, endpoint: str, yyyymm: str) -> dict:
    out = raw_dir(pk) / f"{yyyymm}.parquet"
    if out.exists():
        n = pd.read_parquet(out, columns=[]).shape[0]
        return {"pk": pk, "yyyymm": yyyymm, "rows": n, "status": "exists"}
    first = fetch_page(endpoint, 1)
    total = int(first.get("totalCount", 0))
    frames = [pd.DataFrame(first.get("data", []))]
    pages = -(-total // PER_PAGE)
    for p in range(2, pages + 1):
        frames.append(pd.DataFrame(fetch_page(endpoint, p).get("data", [])))
    df = pd.concat(frames, ignore_index=True).astype("string")
    if len(df) != total:
        raise RuntimeError(f"{pk} {yyyymm}: 행 수 불일치 totalCount={total} 받은 행={len(df)}")
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    return {"pk": pk, "yyyymm": yyyymm, "rows": len(df), "status": "downloaded"}


def period_files(hist: pd.DataFrame) -> pd.DataFrame:
    """config 기간에 걸치는 포털 파일만 (연간 파일은 그 해 전체, 월간 파일은 그 달)."""
    cfg = load_config()["period"]
    y0, y1 = cfg["start"][:4], cfg["end"][:4]
    fd = hist["file_date"]
    keep = (fd.str[:4] >= y0) & (fd.str[:4] <= y1)
    keep &= (fd >= cfg["start"].replace("-", "")) | (hist["kind"] == "annual")
    keep &= fd <= cfg["end"].replace("-", "")
    return hist[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS) + ["all"], default="all")
    ap.add_argument("--source", choices=["portal", "api"], default="portal")
    ap.add_argument("--files", nargs="*", help="포털: 파일기준일자(yyyymmdd) 목록. 생략하면 config 기간 전체")
    ap.add_argument("--months", nargs="*", help="api: yyyymm 목록. 생략하면 전체 버전")
    ap.add_argument("--list", action="store_true", help="버전 목록만 저장하고 종료")
    ap.add_argument("--sleep", type=float, default=8.0, help="포털: 새로 받은 파일 사이 대기(초)")
    a = ap.parse_args()

    keys = list(DATASETS) if a.dataset == "all" else [a.dataset]
    for k in keys:
        pk = DATASETS[k]
        if a.source == "portal" or a.list:
            hist = list_portal_versions(pk)
            print(f"[{k} {pk}] portal files={len(hist)} first={hist.file_date.iloc[0]} last={hist.file_date.iloc[-1]}")
        if a.source == "api" or a.list:
            vers = list_versions(pk)
            print(f"[{k} {pk}] api versions={len(vers)} first={vers.file_date.iloc[0]} last={vers.file_date.iloc[-1]}")
        if a.list:
            continue
        if a.source == "portal":
            sel = hist[hist.file_date.isin(a.files)] if a.files else period_files(hist)
            print(f"  대상 {len(sel)}개")
            for _, v in sel.iterrows():
                res = portal_download(pk, v.uddi, v.file_date)
                print(f"  {res['file_date']} {res['status']} {res['bytes']:,}B", flush=True)
                if res["status"] == "downloaded":
                    time.sleep(a.sleep)
        else:
            if a.months:
                vers = vers[vers.yyyymm.isin(a.months)]
            for _, v in vers.iterrows():
                print(f"  {fetch_version(pk, v.endpoint, v.yyyymm)}")


if __name__ == "__main__":
    main()
