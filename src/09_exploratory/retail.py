"""09_exploratory ② 소매가격 반응 (KAMIS, TASK_09 추가). 탐색적 분석: 판정표 H1–H6은 바꾸지 않는다.

자료: src.01_collect.kamis_retail이 받은 data/raw/kamis/<품목코드>/<YYYYMM>.json (공공데이터포털 15156065).

1) 전국 평균 일별 계열 (T53, data/interim/kamis_retail_daily.csv)
   - 소매(se_cd 01) 행만. 계열 = 품목 × 품종(코드·이름) × 등급(코드·이름) × 단위 × 단위크기.
     2022년 중반에 품종·등급 체계가 바뀌어(예: 고등어 '생선 중품' → '국산(냉장) 大·中') 바뀐 품종은 다른 계열이 된다.
   - 가격 = API의 조사일kg환산가격(exmn_dd_cnvs_prc)을 그날 조사한 시장들에 대해 단순 평균.
     단위가 kg·g인 품목(마른멸치 등)은 원/kg이다. 단위가 마리·손·장인 품목은 API 환산가격이 원/1단위(마리 등)이고
     무게 정보가 없어 kg로 바꾸지 않았다 (`price_unit` 열). 로그 변화만 쓰므로 계열 안에서는 단위가 상관없다.
2) 위판 어종과 맞추기 (config 없음, 이 파일의 MATCH: 품목 → main_set 어종×상태)
   - matched: 위판 main_set=Y에 같은 어종이 있는 소매 품목(고등어·갈치·조기·삼치·물오징어·전복)의 국산 품종 (이름에 '수입'이 있는 품종 제외).
   - matched_fresh: 그중 신선·냉장 품종(이름: 생선, 국산(냉장), 신선 냉장, 냉장)이고 짝인 위판 계열도 '(냉장/신선)'인 것만
     (전복은 위판 main_set이 '(활)'이라 빠진다).
   - all_items: 받은 9개 품목 전부 (명태·마른멸치·김은 위판 main_set에 해당 어종×상태가 없다).
3) 반응 추정 (T54): H1·H4와 같은 관심 변수(시차 0–7 검색·뉴스 16개, 발견 표본 SD로 표준화), 월·요일 더미, 계열 FE,
   계열·날짜 이중 군집, t 자유도 = min(계열 수, 날짜 수) − 1, 누적 효과 Σβ와 TOST(±0.005).
   종속변수 = 계열별 직전 조사일 대비 로그 가격 변화 (간격 ≤ 7일). 소매에는 물량이 없어 vol_shock 통제를 넣지 않는다.
   위판 비교: 06 모형 그대로(main_set 전체, vol_shock 포함), 같은 어종 계열만(vol_shock 포함·제외).
   확인 표본(2023–2025, 사건 E2·E3 ±7일)을 주로, 발견 표본(2019–2022, 사건 E1 ±7일)을 보조로.
   이중 군집 분산 행렬이 음수 분산을 주면(계열이 적을 때) SE를 비워 두고 표시한다. ±0.005가 종속변수 SD의 몇 %인지도 적는다
   (소매 일별 로그 변화 SD는 위판의 약 1/14이라 같은 ±0.005가 상대적으로 훨씬 넓은 경계다).

산출: output/exploratory/T53_retail_series.csv, T54_retail_vs_auction.csv. 실행: python -m src.09_exploratory.retail
"""
from __future__ import annotations

import importlib
import json

import numpy as np
import pandas as pd

from src.common import ROOT, split_date

ec = importlib.import_module("src.09_exploratory.common")
vm = importlib.import_module("src.09_exploratory.volume")
c, rc = ec.c, ec.rc
RAW = ROOT / ec.CFG["paths"]["raw"] / "kamis"
INTERIM = ROOT / "data" / "interim" / "kamis_retail_daily.csv"
REGS, LAG = vm.REGS, vm.LAG

# 소매 품목코드 → 위판 main_set=Y 어종×상태 (같은 어종이 main_set에 있는 품목만; species_state_main_set_2019_2022.csv에서 확인)
MATCH = {"611": "610802_20",   # 고등어 ↔ 고등어(냉장/신선)
         "613": "610300_20",   # 갈치 ↔ 갈치류(냉장/신선)
         "614": "619601_20",   # 조기(참조기 품종) ↔ 참조기(냉장/신선)
         "616": "616808_20",   # 삼치 ↔ 삼치(냉장/신선)
         "619": "640501_20",   # 물오징어 ↔ 살오징어(냉장/신선)
         "653": "621602_10"}   # 전복 ↔ 전복(활)
FRESH = ("생선", "국산(냉장)", "신선 냉장", "냉장")


def read_raw() -> pd.DataFrame:
    files = sorted(RAW.glob("*/*.json"))
    assert files, f"원자료 없음: {RAW}"
    rows = [r for f in files for r in json.loads(f.read_text(encoding="utf-8"))]
    d = pd.DataFrame(rows)
    man = pd.read_csv(RAW / "manifest.csv", dtype=str)
    assert len(d) == man.total_count.astype(int).sum(), "원자료 행 수가 manifest와 다름"
    return d


def daily(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d.se_cd == "01"].copy()
    d["date"] = pd.to_datetime(d.exmn_ymd, format="%Y%m%d")
    d["price"] = pd.to_numeric(d.exmn_dd_cnvs_prc, errors="coerce")
    d = d[d.price > 0]
    key = ["item_cd", "item_nm", "vrty_cd", "vrty_nm", "grd_cd", "grd_nm", "unit", "unit_sz"]
    dup = d.duplicated(key + ["date", "mrkt_cd"]).sum()
    assert dup == 0, f"같은 날·시장·계열 중복 {dup}행"
    g = d.groupby(key + ["date"], as_index=False).agg(price=("price", "mean"), n_markets=("mrkt_cd", "nunique"))
    g["series"] = g.item_cd + "_" + g.vrty_cd + "_" + g.vrty_nm + "_" + g.grd_cd + "_" + g.grd_nm + "_" + g.unit + g.unit_sz
    g["price_unit"] = np.where(g.unit.isin(["kg", "g"]), "원/kg", "원/1" + g.unit)
    g["auction_series"] = g.item_cd.map(MATCH)
    g["set_matched"] = g.auction_series.notna() & ~g.vrty_nm.str.contains("수입")
    # 위판 상태도 '(냉장/신선)'(상태코드 20)인 짝만. 전복은 위판이 '(활)'이라 제외.
    g["set_matched_fresh"] = g.set_matched & g.auction_series.str.endswith("_20").fillna(False) \
        & g.vrty_nm.apply(lambda s: any(f in s for f in FRESH))
    return g.sort_values(["series", "date"]).reset_index(drop=True)


def diff(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    s = g.groupby("series")
    g["gap"] = s.date.diff().dt.days
    g["dlogp"] = np.log(g.price) - np.log(s.price.shift(1))
    g["month"] = g.date.dt.month
    g["dow"] = g.date.dt.dayofweek
    return g[g.gap.notna() & (g.gap <= c.D["max_gap_days"])].reset_index(drop=True)


def attention():
    a, sd = c.attention_both()
    af, _ = c.attention_features(a, sd)
    return af


def run(x, wm, dep, ctrl, rows, meta):
    for test, xx in [("H1_type(all rows)", x), ("H4_type(outside event windows)", x[~wm].reset_index(drop=True))]:
        res = ec.panel_fe(xx, dep, REGS, ctrl)
        dfree = c.n_clusters(xx) - 1
        for v, names in LAG.items():
            rows.append({**meta, "test": test, "attention": v, "stat": "sum_l0_l7", **rc.cum_test(res, names, dfree),
                         "n_obs": int(res.nobs), "n_series": int(xx.series.nunique()), "n_dates": int(xx.date.nunique()),
                         "dep_sd": float(xx[dep].std())})


def main() -> None:
    pd.set_option("display.width", 250)
    g = daily(read_raw())
    INTERIM.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(INTERIM, index=False, encoding="utf-8-sig")
    split = split_date()
    af = attention()
    a0, sd0 = ec.discovery_attention()
    af0, _ = c.attention_features(a0, sd0)

    # 계열 목록 (T53)
    x_all = diff(g)
    t53 = (g.assign(sample=np.where(g.date >= split, "confirmation_2023_2025", "discovery_2019_2022"))
           .groupby(["series", "item_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz", "price_unit",
                     "auction_series", "set_matched", "set_matched_fresh", "sample"], dropna=False)
           .agg(first=("date", "min"), last=("date", "max"), n_days=("date", "size"),
                mean_markets=("n_markets", "mean"), mean_price=("price", "mean")).reset_index())
    sdl = x_all.assign(sample=np.where(x_all.date >= split, "confirmation_2023_2025", "discovery_2019_2022")) \
        .groupby(["series", "sample"]).dlogp.agg(n_diffs="size", sd_dlogp="std").reset_index()
    t53 = t53.merge(sdl, on=["series", "sample"], how="left")
    ec.save(t53, "T53_retail_series")

    # 위판 (같은 모형) — 확인·발견
    S = vm.samples()
    rows = []
    sets = [("retail_matched", "set_matched"), ("retail_matched_fresh", "set_matched_fresh"), ("retail_all_items", None)]
    for label, xa, wa, events in S:
        conf = label.startswith("confirmation")
        xr = x_all[(x_all.date >= split) if conf else (x_all.date < split)]
        xr = rc.merge_att(xr, af, REGS) if conf else xr.merge(af0, on="date", how="left").dropna(subset=REGS)
        wr = c.in_event_window(xr.date) if conf else ec.discovery_event_window(xr.date)
        for name, col in sets:
            m = xr[col].to_numpy() if col else np.ones(len(xr), bool)
            xx = xr[m].reset_index(drop=True)
            run(xx, wr[m], "dlogp", (), rows, {"sample": label, "events": events, "market": "retail", "set": name,
                                               "controls": "none (no volume)"})
        run(xa, wa, "dlogp", ("vol_shock",), rows, {"sample": label, "events": events, "market": "auction",
                                                   "set": "auction_main_set (06 model)", "controls": "vol_shock"})
        mm = xa.series.isin(set(MATCH.values())).to_numpy()
        xm = xa[mm].reset_index(drop=True)
        for ctrl, cname in [(("vol_shock",), "vol_shock"), ((), "none")]:
            run(xm, wa[mm], "dlogp", ctrl, rows, {"sample": label, "events": events, "market": "auction",
                                                  "set": "auction_matched_species", "controls": cname})
        print(f"  {label} 완료", flush=True)
    t54 = pd.DataFrame(rows)
    bad = t54.se.isna()
    t54.loc[bad, "tost_component"] = "SE 산출 불가(이중 군집 분산이 음수, 계열 수 적음)"
    t54["bound_pct_of_dep_sd"] = 100 * rc.BOUND / t54.dep_sd
    t54["holm_p_within_model"] = np.nan
    for _, gg in t54.groupby(["sample", "market", "set", "controls", "test"]):
        t54.loc[gg.index, "holm_p_within_model"] = c.holm(gg.p_two_sided.tolist())
    ec.save(t54, "T54_retail_vs_auction")
    print(t53[t53["sample"] == "confirmation_2023_2025"][["series", "set_matched", "set_matched_fresh", "n_days",
                                                         "mean_markets", "sd_dlogp"]].to_string(index=False))
    print(t54[["sample", "market", "set", "controls", "test", "attention", "coef", "se", "p_two_sided", "ci90_lo",
               "ci90_hi", "p_tost", "tost_component", "n_obs", "n_series", "df_t"]].to_string(index=False))


if __name__ == "__main__":
    main()
