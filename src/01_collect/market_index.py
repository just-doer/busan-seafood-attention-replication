"""01_collect: 시장지수 일별 시세 (FinanceDataReader). KOSPI=KS11, KOSDAQ=KQ11 (config.yaml market_index).

pykrx는 KRX 로그인 없이 지수를 받지 못해 FinanceDataReader를 쓴다 (open_issues #3 결정).
원 응답을 data/raw/market_index/<심볼>_<시작>_<종료>_<수집일시>.parquet 로 저장한다 (덮어쓰지 않음).
확인 표본 잠금: 콘솔에는 전체 기간의 시작·종료일만, 통계는 발견 표본(분할일 전)만 출력한다.

실행: python -m src.01_collect.market_index
"""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import version

import pandas as pd

from src.common import discovery_only, load_config, log_api_call, path


def fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
    import FinanceDataReader as fdr

    df = fdr.DataReader(symbol, start, end)
    log_api_call("financedatareader", f"fdr://DataReader/{symbol}?start={start}&end={end}", 200 if len(df) else None,
                 rows=len(df), fdr_version=version("finance-datareader"))
    return df


def main() -> None:
    cfg = load_config()
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    out_dir = path("raw") / "market_index"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    for name, sym in cfg["market_index"].items():
        df = fetch(sym, start, end)
        if df.empty:
            raise RuntimeError(f"{name}({sym}) 응답 없음")
        df.index.name = "Date"
        out = out_dir / f"{sym}_{start}_{end}_{stamp}.parquet"
        df.reset_index().to_parquet(out, index=False)
        disc = discovery_only(df.reset_index(), "Date")
        print(f"[{name} {sym}] 저장 {out.name} | 전체 기간 시작 {df.index.min().date()} 종료 {df.index.max().date()}")
        print(f"   발견 표본: 거래일 {len(disc)}, 열 {list(df.columns)}, Close 결측 {int(disc['Close'].isna().sum())}, "
              f"Close<=0 {int((disc['Close'] <= 0).sum())}")


if __name__ == "__main__":
    main()
