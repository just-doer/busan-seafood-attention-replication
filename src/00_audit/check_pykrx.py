"""TASK_01-4: pykrx로 일별 주가·지수를 KRX 로그인 없이 받을 수 있는지 확인 (2022년 1월, 발견 표본).

실행: python -m src.00_audit.check_pykrx
"""
import traceback

from src.common import log_api_call

TESTS = {
    "종목 OHLCV (한성기업 003680)": lambda s: s.get_market_ohlcv("20220103", "20220114", "003680"),
    "KOSPI 지수 OHLCV (1001)": lambda s: s.get_index_ohlcv("20220103", "20220114", "1001"),
    "업종 분류 (KOSPI, 20220103)": lambda s: s.get_market_sector_classifications("20220103", "KOSPI"),
}


def main() -> None:
    from pykrx import stock

    for name, fn in TESTS.items():
        try:
            df = fn(stock)
            ok = df is not None and len(df) > 0
            print(f"[{'OK' if ok else 'EMPTY'}] {name}: rows={0 if df is None else len(df)} cols={[] if df is None else list(df.columns)[:8]}")
            log_api_call("pykrx", f"pykrx://{name}", 200 if ok else None, note="" if ok else "empty")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")
            log_api_call("pykrx", f"pykrx://{name}", None, note=f"{type(e).__name__}: {str(e)[:200]}")
            traceback.print_exc(limit=1)


if __name__ == "__main__":
    main()
