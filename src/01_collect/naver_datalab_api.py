"""01_collect: 네이버 데이터랩 검색어 트렌드 API (NAVER API HUB 경유) — 일별 상대지수.

**예비 경로** (2026-12-10 연구자 결정: 네이버 자료는 웹 데이터랩 엑셀로 확정, src.01_collect.naver_datalab).
이 모듈은 엑셀 경로를 쓸 수 없을 때만 쓴다. 2026-12-10 시험 호출은 401 Authentication Failed.

데이터랩 ratio는 '한 요청 안에서' 최댓값=100으로 정규화된다. 그래서 기간을 나눠 따로 요청한다:
  discovery : period.start ~ split 전날 (2019-01-01 ~ 2022-12-31, 발견 표본 단독 정규화)
  full      : period.start ~ period.end (2019-01-01 ~ 2025-12-31, 확인 표본 포함 → 04_split 전까지 통계 금지)
세 검색어 그룹(config.yaml attention.naver_groups)은 같은 척도가 되도록 한 요청에 함께 넣는다.

인증: .env 의 NAVER_CLIENT_ID → X-NCP-APIGW-API-KEY-ID, NAVER_CLIENT_SECRET → X-NCP-APIGW-API-KEY.
키 값은 출력·로그하지 않는다 (logs/api_calls.jsonl 에는 주소·상태·요청 본문만).

산출 (덮어쓰지 않음): data/raw/naver/api_search_<window>_<start>_<end>_<stamp>.json  (요청+원 응답)
                      data/raw/naver/api_search_<window>_<start>_<end>_<stamp>.parquet (long 형식)

실행: python -m src.01_collect.naver_datalab_api [--window discovery full] [--test]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import pandas as pd
import requests

from src.common import get_secret, load_config, log_api_call, path, redact_text, split_date

URL = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
SOURCE = "naver-apihub-datalab"


def window_dates(window: str) -> tuple[str, str]:
    cfg = load_config()
    start = cfg["period"]["start"]
    if window == "discovery":
        end = (split_date() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    elif window == "full":
        end = cfg["period"]["end"]
    else:
        raise ValueError(window)
    return start, end


def fetch(start: str, end: str, groups: dict[str, list[str]], time_unit: str = "date", note: str = "") -> dict:
    body = {
        "startDate": start,
        "endDate": end,
        "timeUnit": time_unit,
        "keywordGroups": [{"groupName": g, "keywords": kws} for g, kws in groups.items()],
    }
    headers = {
        "X-NCP-APIGW-API-KEY-ID": get_secret("NAVER_CLIENT_ID"),
        "X-NCP-APIGW-API-KEY": get_secret("NAVER_CLIENT_SECRET"),
        "Content-Type": "application/json",
    }
    r = requests.post(URL, headers=headers, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), timeout=60)
    log_api_call(SOURCE, URL, r.status_code, note=(note + " " + ("" if r.ok else r.text[:300])).strip(), body=body)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {redact_text(r.text[:300])}")
    return {"request": body, "response": r.json()}


def to_long(payload: dict) -> pd.DataFrame:
    rows = []
    for res in payload["response"]["results"]:
        for d in res["data"]:
            rows.append({"group": res["title"], "keywords": "|".join(res["keywords"]),
                         "date": d["period"], "ratio": d["ratio"]})
    df = pd.DataFrame(rows, columns=["group", "keywords", "date", "ratio"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", nargs="+", choices=["discovery", "full"], default=["discovery", "full"])
    ap.add_argument("--test", action="store_true", help="2019-01-01~2019-01-07 한 번만 호출, 저장하지 않음")
    a = ap.parse_args()
    groups = load_config()["attention"]["naver_groups"]

    if a.test:
        p = fetch("2019-01-01", "2019-01-07", groups, note="test")
        df = to_long(p)
        print(f"시험 호출 OK: 그룹 {df.group.nunique()}개, 행 {len(df)}개 (저장 안 함)")
        return

    out_dir = path("raw") / "naver"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    split = split_date()
    for w in a.window:
        start, end = window_dates(w)
        payload = fetch(start, end, groups, note=w)
        stem = f"api_search_{w}_{start}_{end}_{stamp}"
        with open(out_dir / f"{stem}.json", "x", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        df = to_long(payload)
        df.to_parquet(out_dir / f"{stem}.parquet", index=False)
        print(f"[{w}] 저장 {stem}.json/.parquet  행 {len(df)}")
        print(f"  수록 시작·종료: {df.date.min().date()} ~ {df.date.max().date()}")
        disc = df[df.date < split]
        if w == "discovery":  # 통계는 발견 표본 단독 정규화 파일에서만
            days = pd.date_range(start, end)
            for g, x in disc.groupby("group", sort=False):
                print(f"  {g}: 응답 일수 {x.date.nunique()}/{len(days)}, 0 아닌 날 {(x.ratio > 0).sum()}, "
                      f"최댓값 {x.ratio.max():.1f} ({x.loc[x.ratio.idxmax(), 'date'].date()})")


if __name__ == "__main__":
    main()
