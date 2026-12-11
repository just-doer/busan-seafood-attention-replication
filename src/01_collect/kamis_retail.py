"""KAMIS 소매가격 수집 (공공데이터포털 15156065, 한국농수산식품유통공사_기간별 소매가격 정보 조회). TASK_09 탐색적 분석용.

- 호출: https://apis.data.go.kr/B552845/periodRetail/price, 필수 조건 cond[exmn_ymd::GTE]·cond[exmn_ymd::LTE](YYYYMMDD).
  품목코드 cond[item_cd::EQ]로 품목별·월별로 나눠 받는다 (월 단위가 빠르다). 한 페이지 최대 1,000행.
- 키: .env의 DATA_GO_KR_KEY. 키 값은 출력·저장하지 않는다.
- 저장: data/raw/kamis/<item_cd>/<YYYYMM>.json (API가 준 item 목록 그대로). 이미 있는 파일은 다시 받지 않는다 (원자료 불변).
  받은 행 수가 totalCount와 다르면 저장하지 않고 멈춘다.
- 목록: data/raw/kamis/manifest.csv (품목, 월, totalCount, 받은 시각).
- 품목·기간은 config.yaml kamis 블록.

실행: python -m src.01_collect.kamis_retail
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

from src.common import ROOT, load_config

URL = "https://apis.data.go.kr/B552845/periodRetail/price"
CFG = load_config()
K = CFG["kamis"]
OUT = ROOT / CFG["paths"]["raw"] / "kamis"


def months(start: str, end: str) -> list[tuple[str, str, str]]:
    out = []
    for m in pd.period_range(start[:7], end[:7], freq="M"):
        lo = max(pd.Timestamp(start), m.start_time).strftime("%Y%m%d")
        hi = min(pd.Timestamp(end), m.end_time).strftime("%Y%m%d")
        out.append((m.strftime("%Y%m"), lo, hi))
    return out


def get(key: str, params: dict) -> dict:
    p = {"serviceKey": key, "returnType": "JSON", **params}
    for attempt in range(6):
        try:
            r = requests.get(URL, params=p, timeout=180)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                body = r.json()["response"]["body"]
                return body
            msg = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError, KeyError) as e:
            msg = type(e).__name__
        wait = 5 * 2 ** attempt
        print(f"  재시도 {attempt + 1} ({msg}), {wait}s 대기", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"호출 실패: {params}")


def fetch(key: str, item: str, lo: str, hi: str) -> tuple[list[dict], int]:
    rows, page, total = [], 1, None
    while True:
        b = get(key, {"pageNo": page, "numOfRows": 1000, "cond[exmn_ymd::GTE]": lo, "cond[exmn_ymd::LTE]": hi,
                      "cond[item_cd::EQ]": item})
        total = int(b["totalCount"])
        it = b["items"]["item"] if b.get("items") else []
        it = it if isinstance(it, list) else [it]
        rows += it
        time.sleep(K["sleep_sec"])
        if len(rows) >= total or not it:
            return rows, total
        page += 1


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ["DATA_GO_KR_KEY"]
    man_p = OUT / "manifest.csv"
    man = pd.read_csv(man_p, dtype=str).to_dict("records") if man_p.exists() else []
    for item in K["items"]:
        d = OUT / str(item)
        d.mkdir(parents=True, exist_ok=True)
        for ym, lo, hi in months(K["start"], K["end"]):
            f = d / f"{ym}.json"
            if f.exists():
                continue
            rows, total = fetch(key, str(item), lo, hi)
            keys = {(r["exmn_ymd"], r["mrkt_cd"], r["vrty_cd"], r["grd_cd"], r["se_cd"]) for r in rows}
            if len(rows) != total:
                raise RuntimeError(f"{item} {ym}: 받은 행 {len(rows)} ≠ totalCount {total}")
            f.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            man.append({"item_cd": item, "month": ym, "from": lo, "to": hi, "total_count": total,
                        "unique_keys": len(keys), "fetched_at": datetime.now().isoformat(timespec="seconds")})
            pd.DataFrame(man).to_csv(man_p, index=False, encoding="utf-8-sig")
            print(f"{item} {ym} {total}행 (고유 {len(keys)})", flush=True)
    print("완료", len(man), "개 파일")


if __name__ == "__main__":
    main()
