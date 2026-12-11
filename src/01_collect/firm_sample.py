"""01_collect: 기업 표본 확정 (연구자 결정 = config.yaml firm_sample).

입력: data/interim/firm_candidates.csv (python -m src.01_collect.firms)
처리:
  1) 후보 + config의 add 기업 → config의 exclude 제외 → conditional 규칙 판정
  2) 기업별 일별 주가(pykrx, 수정주가 adjusted=True)로 거래 가능 기간 확인, 원 응답은 data/raw/stock_price/에 저장
  3) 표본 기간: max(분석 시작, 상장일) ~ min(분석 종료, 폐지일, config end)
  4) 소속 시장: 현재 상장사는 KIND 상장법인목록, 폐지 기업은 KIND 상장폐지 현황을 시장별로 조회해 판정
확인 표본 잠금: 전체 기간에 대해서는 첫·마지막 거래일만 기록하고, 거래일 수·거래량 0 일수는 발견 표본에서만 센다.
산출: data/interim/firm_sample.csv

실행: python -m src.01_collect.firm_sample
"""
from __future__ import annotations

import glob
import importlib
import io
from datetime import datetime

import pandas as pd
import requests

from src.common import ROOT, load_config, log_api_call, path, split_date

firms = importlib.import_module("src.01_collect.firms")

MARKET_TYPES = {"1": "유가", "2": "코스닥", "6": "코넥스"}


def delisted_market(from_date: str, to_date: str) -> dict[str, str]:
    """KIND 상장폐지 현황을 시장별로 조회해 {종목코드: 시장} 을 만든다."""
    url = "https://kind.krx.co.kr/investwarn/delcompany.do"
    out = {}
    for code, name in MARKET_TYPES.items():
        data = {"method": "searchDelCompanySub", "forward": "delcompany_down", "currentPageSize": "3000",
                "pageIndex": "1", "marketType": code, "fromDate": from_date, "toDate": to_date}
        r = requests.post(url, data=data, headers=firms.UA, timeout=60)
        log_api_call("krx-kind-delisted", url, r.status_code, form={k: v for k, v in data.items() if v})
        r.raise_for_status()
        raw = firms.raw("krx") / f"kind_delisted_m{code}_{from_date}_{to_date}_{firms._stamp()}.html"
        if not raw.exists():
            raw.write_bytes(r.content)
        df = pd.read_html(io.StringIO(r.content.decode("cp949", errors="replace")), header=0,
                          converters={"종목코드": str})[0]
        for t in df["종목코드"].astype(str).str.zfill(6):
            out[t] = name
    return out


def fetch_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    from pykrx import stock

    df = stock.get_market_ohlcv(start.replace("-", ""), end.replace("-", ""), ticker, adjusted=True)
    log_api_call("pykrx", f"pykrx://get_market_ohlcv/{ticker}?start={start}&end={end}&adjusted=True",
                 200 if len(df) else None, rows=len(df))
    d = path("raw") / "stock_price"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    out = d / f"{ticker}_pykrx_adj_{start}_{end}_{stamp}.parquet"
    if not out.exists() and len(df):
        df.rename_axis("Date").reset_index().to_parquet(out, index=False)
    return df


def main() -> None:
    cfg = load_config()
    p0, p1 = pd.Timestamp(cfg["period"]["start"]), pd.Timestamp(cfg["period"]["end"])
    fs = cfg["firm_sample"]

    cand = pd.read_csv(path("interim") / "firm_candidates.csv", dtype=str)
    cand["stock_code"] = cand["종목코드"].str.zfill(6)
    corp = firms.fetch_corp_codes()

    rows = []
    for _, c in cand.iterrows():
        rows.append({"stock_code": c.stock_code, "corp_code": c.corp_code, "name": c["회사명"], "tier": c.tier,
                     "market": c.get("시장구분"), "krx_industry": c.get("업종"), "induty_code": c.induty_code,
                     "hq": " ".join(str(c.adres).split()[:2]) if isinstance(c.adres, str) else None,
                     "listed": c.get("상장일"), "delisted": c.get("폐지일자")})
    for t, a in fs.get("add", {}).items():
        m = corp[corp.stock_code == t]
        cc = m.corp_code.iloc[0] if len(m) else None
        j = firms.fetch_company(cc) if cc else {}
        rows.append({"stock_code": t, "corp_code": cc, "name": a["name"], "tier": "added", "market": None,
                     "krx_industry": None, "induty_code": j.get("induty_code"),
                     "hq": " ".join(str(j.get("adres", "")).split()[:2]) or None, "listed": None, "delisted": None})
    s = pd.DataFrame(rows).drop_duplicates("stock_code")

    # 시장·상장일 보완: 현재 상장사는 KIND 목록, 폐지 기업은 KIND 폐지 현황(시장별)
    kind = firms.fetch_kind_list().assign(stock_code=lambda d: d["종목코드"].str.zfill(6)).set_index("stock_code")
    dmk = delisted_market(cfg["period"]["start"], cfg["period"]["end"])
    dl = firms.fetch_kind_delisted(cfg["period"]["start"], cfg["period"]["end"])
    dl["stock_code"] = dl["종목코드"].astype(str).str.zfill(6)
    dl = dl.set_index("stock_code")
    for i, r in s.iterrows():
        if r.stock_code in kind.index:
            s.at[i, "market"] = kind.at[r.stock_code, "시장구분"]
            s.at[i, "listed"] = kind.at[r.stock_code, "상장일"]
            s.at[i, "krx_industry"] = s.at[i, "krx_industry"] or kind.at[r.stock_code, "업종"]
        elif r.stock_code in dmk:
            s.at[i, "market"] = dmk[r.stock_code]
        if r.stock_code in dl.index:
            s.at[i, "delisted"] = dl.at[r.stock_code, "폐지일자"]

    s["is_holding"] = s.stock_code.map(lambda t: bool(fs.get("add", {}).get(t, {}).get("is_holding", False)))
    s["include"], s["decision"] = True, "규칙 기반 후보 (제외 결정 없음)"
    for t, why in fs.get("include_confirmed", {}).items():
        s.loc[s.stock_code == t, "decision"] = f"포함: {why}"
    for t, why in fs.get("exclude", {}).items():
        s.loc[s.stock_code == t, ["include", "decision"]] = [False, f"제외: {why}"]
    for t, a in fs.get("add", {}).items():
        s.loc[s.stock_code == t, "decision"] = f"추가: {a['note']}"

    # 표본 기간과 주가 확인 (제외 기업도 제외 근거 기록을 위해 확인)
    s["sample_start"] = s.listed.map(lambda d: max(p0, pd.Timestamp(d)) if isinstance(d, str) and d else p0)
    s["sample_end"] = s.delisted.map(lambda d: min(p1, pd.Timestamp(d)) if isinstance(d, str) and d else p1)
    for t, a in fs.get("add", {}).items():
        if a.get("end"):
            s.loc[s.stock_code == t, "sample_end"] = s.loc[s.stock_code == t, "sample_end"].clip(upper=pd.Timestamp(a["end"]))
    for col in ["first_trade", "last_trade", "n_days_disc", "zero_vol_days_disc"]:
        s[col] = None
    disc_end = split_date()
    for i, r in s[s.sample_start <= s.sample_end].iterrows():
        px = fetch_prices(r.stock_code, r.sample_start.strftime("%Y-%m-%d"), r.sample_end.strftime("%Y-%m-%d"))
        if len(px):
            s.at[i, "first_trade"], s.at[i, "last_trade"] = px.index.min().date(), px.index.max().date()
            d = px[px.index < disc_end]
            s.at[i, "n_days_disc"], s.at[i, "zero_vol_days_disc"] = len(d), int((d["거래량"] == 0).sum())
        else:
            s.at[i, "first_trade"] = s.at[i, "last_trade"] = None

    for t, a in fs.get("conditional", {}).items():
        has = s.loc[s.stock_code == t, "first_trade"].notna().any()
        verdict = "포함 (분석 기간 주가 있음)" if has else "제외 (분석 기간 주가 없음)"
        s.loc[s.stock_code == t, ["include", "decision"]] = [bool(has), f"조건부 {a['note']} → {verdict}"]

    s["sample_start"] = s.sample_start.dt.date
    s["sample_end"] = s.sample_end.dt.date
    cols = ["include", "is_holding", "stock_code", "corp_code", "name", "market", "tier", "krx_industry", "induty_code",
            "hq", "listed", "delisted", "sample_start", "sample_end", "first_trade", "last_trade", "n_days_disc",
            "zero_vol_days_disc", "decision"]
    s = s[cols].sort_values(["include", "tier", "stock_code"], ascending=[False, True, True])
    out = path("interim") / "firm_sample.csv"
    s.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"표본 {int(s.include.sum())}개 포함 / {int((~s.include).sum())}개 제외 → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
