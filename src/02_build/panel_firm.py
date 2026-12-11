"""02_build: 기업 패널 — 날짜 × 기업 (data/final/panel_firm.parquet).

입력
  - data/interim/firm_sample.csv (include=True 11개사)
  - data/raw/stock/<종목코드>_pykrx_adj_*.parquet (수정주가, 수익률 계산용)
  - data/raw/stock/<종목코드>_fdr_*.parquet (대조용, 2019–2022 수정 방식 확인에만)
  - data/raw/market_index/{KS11,KQ11}_*.parquet (FinanceDataReader)
  - data/interim/exposure_shares_fy2021.csv (주분석: 품목 단순합 분모)
    data/interim/exposure_shares_fy2021_reported.csv (강건성: 공시 총계 분모)
계산
  - ret = 수정 종가의 일별 단순수익률 (pct_change(fill_method=None): 결측을 앞 값으로 채우지 않음), logret = log(종가_t / 종가_{t-1}) (종목별 첫 거래일은 결측)
  - mkt_ret = 소속 시장지수 종가의 일별 단순수익률 (유가→KOSPI KS11, 코스닥→KOSDAQ KQ11)
  - 노출 비중(FY2021, 0–1): sh_distant(원양), sh_coastal(연근해양식), sh_surimi(가공_연육),
    sh_proc_other(가공_기타), sh_excl(제외). *_rep 는 공시 총계 분모 (강건성).
확인 표본 잠금: 2023 이후 행은 저장·병합하되 행 수와 키 중복만 확인한다. 통계·대조는 2019–2022만.
실행: python -m src.02_build.panel_firm
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import load_config, path, split_date

MARKET_INDEX = {"유가": "KOSPI", "코스닥": "KOSDAQ"}
SHARE_COLS = {"원양": "sh_distant", "연근해양식": "sh_coastal", "가공_연육": "sh_surimi",
              "가공_기타": "sh_proc_other", "제외": "sh_excl"}


def one(pattern: str):
    fs = sorted((path("raw")).glob(pattern))
    if len(fs) != 1:
        raise RuntimeError(f"{pattern}: 파일 {len(fs)}개 (1개여야 함)")
    return fs[0]


def index_returns() -> pd.DataFrame:
    sym = load_config()["market_index"]
    out = []
    for name, code in sym.items():
        d = pd.read_parquet(one(f"market_index/{code}_*.parquet"))
        d = d.rename(columns={"Date": "date"}) if "Date" in d else d.reset_index().rename(columns={"index": "date"})
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        out.append(pd.DataFrame({"date": d.date, "mkt_index": name, "mkt_close": d.Close.values,
                                 "mkt_ret": d.Close.pct_change(fill_method=None).values}))
    return pd.concat(out, ignore_index=True)


def shares(fname: str, suffix: str) -> pd.DataFrame:
    s = pd.read_csv(path("interim") / fname, dtype={"stock_code": str})
    s = s[["stock_code"] + list(SHARE_COLS)].rename(columns={k: v + suffix for k, v in SHARE_COLS.items()})
    for c in s.columns[1:]:
        s[c] = s[c] / 100.0
    return s


def main() -> None:
    split = split_date()
    firms = pd.read_csv(path("interim") / "firm_sample.csv", dtype=str)
    firms = firms[firms.include == "True"]
    idx = index_returns()
    sh_main, sh_rep = shares("exposure_shares_fy2021.csv", ""), shares("exposure_shares_fy2021_reported.csv", "_rep")
    # 노출 비중 매칭 검사 (Codex 재검토 10.5): 표본 기업이 두 비중표에 모두 있어야 한다. 없으면 저장하지 않고 멈춘다.
    need = set(firms.stock_code)
    for lab, t in [("주분석(품목 단순합)", sh_main), ("공시 총계", sh_rep)]:
        assert not t.stock_code.duplicated().any(), f"{lab} 비중표 종목코드 중복"
        miss = sorted(need - set(t.stock_code))
        assert not miss, f"{lab} 비중표에 없는 표본 기업: {miss}"
    sh = sh_main.merge(sh_rep, on="stock_code", how="inner", validate="one_to_one")
    assert need <= set(sh.stock_code)
    rows, adj_check = [], []
    for _, f in firms.iterrows():
        d = pd.read_parquet(one(f"stock/{f.stock_code}_pykrx_adj_*.parquet")).sort_values("date")
        d["date"] = pd.to_datetime(d["date"])
        # 날짜 경계: 수집 시작일 이상, 기업별 표본 종료일 이하 (Codex 리뷰 4절)
        assert d.date.min() >= pd.Timestamp(load_config()["period"]["start"]), f.stock_code
        assert d.date.max() <= pd.Timestamp(f.sample_end), f.stock_code
        assert not d.date.duplicated().any(), f.stock_code
        d["ret"] = d.close.pct_change(fill_method=None)  # 결측을 앞 값으로 채우지 않는다 (Codex 리뷰 L2)
        d["logret"] = np.log(d.close / d.close.shift(1))
        d["zero_volume"] = d.volume == 0
        d["mkt_index"] = MARKET_INDEX[f.market]
        d = d.assign(name=f["name"], corp_code=f.corp_code, market=f.market, is_holding=f.is_holding == "True",
                     sample_end=pd.Timestamp(f.sample_end))
        rows.append(d[["date", "stock_code", "corp_code", "name", "market", "mkt_index", "is_holding", "sample_end",
                       "open", "high", "low", "close", "volume", "zero_volume", "ret", "logret"]])
        # 수정 방식 대조 (2019–2022만): pykrx 수정 종가 vs FinanceDataReader 종가
        r = pd.read_parquet(one(f"stock/{f.stock_code}_fdr_*.parquet"))
        r["date"] = pd.to_datetime(r["date"])
        m = d[d.date < split][["date", "close", "ret"]].merge(r[r.date < split][["date", "close"]], on="date",
                                                              how="outer", suffixes=("", "_fdr"), indicator=True)
        both = m[m._merge == "both"].sort_values("date")
        ret_fdr = both.close_fdr.pct_change(fill_method=None)  # 대조용도 결측을 앞 값으로 채우지 않는다
        adj_check.append({"name": f["name"], "dates_only_one_side": int((m._merge != "both").sum()),
                          "close_diff_days": int((~np.isclose(both.close, both.close_fdr)).sum()),
                          "ret_diff_days": int((~np.isclose(both.ret.fillna(0), ret_fdr.fillna(0), atol=1e-9)).sum())})
    panel = pd.concat(rows, ignore_index=True)
    n_before = len(panel)
    panel = panel.merge(idx, on=["date", "mkt_index"], how="left", validate="many_to_one").merge(
        sh, on="stock_code", how="left", validate="many_to_one")
    assert len(panel) == n_before
    share_cols = [c for c in sh.columns if c != "stock_code"]
    n_sh_na = int(panel[share_cols].isna().any(axis=1).sum())
    assert n_sh_na == 0, f"노출 비중 결측 행 {n_sh_na}"
    # 종가·지수 종가는 양수·유한값이어야 한다 (Codex 리뷰 L2). 위반이면 저장하지 않고 멈춘다.
    for c in ("close", "mkt_close"):
        v = panel[c]
        assert (v.notna() & np.isfinite(v) & (v > 0)).all(), f"{c}: 결측·무한대·0 이하 값"
    panel["sample"] = np.where(panel.date < split, "discovery", "confirm")
    first = ["date", "stock_code", "sample"]
    panel = panel[first + [c for c in panel.columns if c not in first]].sort_values(["stock_code", "date"])
    panel = panel.reset_index(drop=True)

    dup = int(panel.duplicated(["date", "stock_code"]).sum())
    assert dup == 0, f"키 중복 {dup}"
    out = path("final")
    out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out / "panel_firm.parquet", index=False)

    disc = panel[panel["sample"] == "discovery"]
    print(f"panel_firm: 행 {len(panel):,} (2019–2022 {len(disc):,} / 2023~ {len(panel) - len(disc):,}), "
          f"기업 {panel.stock_code.nunique()}, 키 중복 {dup}")
    print(f"  [2019–2022] 지수 수익률 못 붙은 행 {int(disc.mkt_close.isna().sum())}, "
          f"노출 비중 열 {len(share_cols)}개 결측 0 (저장 전 검사), "
          f"거래량 0 행 {int(disc.zero_volume.sum())}")
    print("  [2019–2022] pykrx 수정주가 vs FinanceDataReader 대조:")
    print(pd.DataFrame(adj_check).to_string(index=False))


if __name__ == "__main__":
    main()
