"""01_collect: 표본 기업 일별 주가 (pykrx, 로그인 불필요).

표본: data/interim/firm_sample.csv 의 include=True (11개사).
기간: config period.start ~ 종목별 끝. 상장폐지 종목(동원F&B)은 마지막 거래일(last_trade)까지만.
주 자료: pykrx 수정주가(adjusted=True) — 수익률 계산용.
대조 자료: FinanceDataReader 일별 시세 — 수정 방식 확인용 (open_issues #3).
  (pykrx adjusted=False 는 KRX 로그인이 필요해 2026-12-10 빈 응답 → FinanceDataReader로 대체)

산출 (덮어쓰지 않음): data/raw/stock/<종목코드>_{pykrx_adj|fdr}_<start>_<end>.parquet
확인 표본 잠금: 2023 이후 구간은 행 수·키 중복만 본다. 통계는 2019–2022만.

실행: python -m src.01_collect.stock_prices
"""
from __future__ import annotations

import time

import pandas as pd

from src.common import load_config, log_api_call, path, split_date


def fetch(ticker: str, start: str, end: str, kind: str) -> pd.DataFrame:
    if kind == "pykrx_adj":
        from pykrx import stock

        df = stock.get_market_ohlcv(start.replace("-", ""), end.replace("-", ""), ticker, adjusted=True)
        log_api_call("pykrx", f"pykrx://get_market_ohlcv/{ticker}?start={start}&end={end}&adjusted=True",
                     200 if len(df) else None, rows=len(df))
        df = df.rename_axis("date").reset_index()
        return df.rename(columns={"시가": "open", "고가": "high", "저가": "low", "종가": "close",
                                  "거래량": "volume", "거래대금": "value", "등락률": "chg_pct"})
    import FinanceDataReader as fdr

    df = fdr.DataReader(ticker, start, end)
    log_api_call("fdr", f"fdr://DataReader/{ticker}?start={start}&end={end}", 200 if len(df) else None, rows=len(df))
    df = df.rename_axis("date").reset_index()
    return df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                              "Volume": "volume", "Change": "chg"})


def main() -> None:
    cfg = load_config()
    split = split_date()
    s = pd.read_csv(path("interim") / "firm_sample.csv", dtype=str)
    s = s[s.include == "True"]
    out_dir = path("raw") / "stock"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = cfg["period"]["start"]
    for _, f in s.iterrows():
        end = f.last_trade if isinstance(f.delisted, str) and f.delisted else cfg["period"]["end"]
        for kind in ("pykrx_adj", "fdr"):
            out = out_dir / f"{f.stock_code}_{kind}_{start}_{end}.parquet"
            if out.exists():
                df = pd.read_parquet(out)
                status = "exists"
            else:
                df = fetch(f.stock_code, start, end, kind)
                if df.empty:
                    raise RuntimeError(f"{f['name']} {kind}: 빈 응답")
                df.insert(0, "stock_code", f.stock_code)
                df.to_parquet(out, index=False)
                status = "downloaded"
                time.sleep(1.0)
            dup = int(df.duplicated(["date"]).sum())
            n_pre = int((df.date < split).sum())
            n_post = int((df.date >= split).sum())
            zero_pre = int(((df.date < split) & (df["volume"] == 0)).sum())
            print(f"{f['name']:<6} {kind} {status}: {df.date.min().date()}~{df.date.max().date()} "
                  f"행 2019–22 {n_pre} / 2023~ {n_post}, 날짜 중복 {dup}, 거래량0(2019–22) {zero_pre}", flush=True)


if __name__ == "__main__":
    main()
