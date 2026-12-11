"""02_build: 가격 패널 — 날짜 × 위판장 × 어종 (data/final/panel_price.parquet).

원천: 해양수산부 일자별 위탁판매현황 (data.go.kr 15102791, 거래 단위) — 설계서 '가격 Y1'.
  위판중량(kg)·위판금액(원)을 (위판일자, 위판장코드, 수산물표준코드)로 합산하고, 어종상태별로도 나눠 합산한다.
  가격 = 위판금액 합 / 위판중량 합 (원/kg, 중량 > 0 일 때).
대조: 위판장별어종별집계 (15102794) 와 2019–2022 구간에서 같은 키의 중량·금액 합을 비교한다.

주 분석 범위: 전국 수협 위판장 (2026-12-10 연구자 결정, open_issues #14).
  부산공동어시장은 15102791·15102794 자료에 없어 플래그를 만들지 않는다.
부산 지역 표시 is_busan_region ('Y' / 'N'), 근거는 busan_region_basis (2026-12-10 연구자 확정, open_issues #14):
  산지조합코드로만 정한다. **거래 시점의 산지조합코드**로 판정한다 (Codex 리뷰 H1).
  - 산지조합코드 374 부산시수산업협동조합, 355 기장수산업협동조합 → Y
  - 업종별 수협(근해통발·멸치권현망·잠수기) → N, 근거 "업종별 수협, 위판 장소 확인 불가"
  - 그 밖 → N
  위판장 목록: data/interim/busan_region_markets.csv (2019–2022 자료로만 만듦).

코드표 (Codex 리뷰 H1): 위판장명·산지조합명·어종명과 *_n_names 는 2019–2022 행으로만 만든다.
  2023 이후 행은 같은 코드표를 적용만 하고, 코드표에 없는 코드는 이름을 비우고
  data/interim/confirm_new_codes_price.csv 로 뺀다 (내용은 출력하지 않음).
거래 행 정리는 src/02_build/wipan_tx.py (숫자 오류·빈 어종코드 제외, 단계별 행 수 기록).
중량 ≤ 0 또는 금액 ≤ 0 거래는 단가 계산에서 뺀다 (2026-12-10 연구자 결정, open_issues #18).
  패널의 중량·금액 합에서도 빠지므로 집계 파일 대조는 ① 그대로 ② 제외 거래를 되돌려 더한 값 두 가지로 한다.
  2019–2022 제외 행: data/interim/nonpositive_tx_2019_2022.csv

확인 표본 잠금: 2023 이후 행은 저장·병합하되 행 수와 키 중복만 확인한다. 통계·대조는 2019–2022만.
실행: python -m src.02_build.panel_price
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from src.common import load_config, path, split_date

wr = importlib.import_module("src.02_build.wipan_read")
tx = importlib.import_module("src.02_build.wipan_tx")

DAILY, AGG = "15102791", "15102794"
KEY = ["date", "market_code", "species_code"]
STATE_GROUP = {"10": "live", "20": "fresh", "30": "frozen"}  # 그 밖(40 건어, 50 가공, 99 없음 등)은 other
GROUPS = ["live", "fresh", "frozen", "other"]
BUSAN_UNION = tx.BUSAN_UNION
_num = tx.num  # panel_species 등 기존 호출 호환

DAILY_COLS = {"위판일자": "date", "산지조합코드": "union_code", "산지조합명": "union_name",
              "위판장코드": "market_code", "위판장명": "market_name", "수산물표준코드": "species_code",
              "수산물표준코드명": "species_name", "어종상태코드": "state_code",
              "위판중량": "kg", "위판금액": "sales"}
AGG_COLS = {"위판일자": "date", "위판장코드": "market_code", "수산물표준코드": "species_code",
            "물량(킬로그램)": "kg", "총 판매액": "sales"}
NAME_COLS = [("market_code", "market_name"), ("union_code", "union_name"), ("species_code", "species_name")]


def build_daily() -> tuple[pd.DataFrame, dict, pd.DataFrame, list[dict], pd.DataFrame]:
    cfg = load_config()["period"]
    split = split_date()
    parts, log = [], []
    names = {c: [] for c, _ in NAME_COLS}
    pairs, excl = [], []
    for src, month, df in wr.iter_months(DAILY, list(DAILY_COLS)):
        df = df.rename(columns=DAILY_COLS)
        df, st, ex = tx.clean(df, cfg["start"], cfg["end"], split)
        excl.append(ex)
        for c, n in NAME_COLS:
            names[c].append(tx.name_rows(df, c, n, split))
        pairs.append(df[df.date < split][["market_code", "union_code"]].drop_duplicates())
        df["sg"] = df.state_code.map(STATE_GROUP).fillna("other")
        g = df.groupby(KEY + ["union_code", "sg"], sort=False).agg(
            kg=("kg", "sum"), sales=("sales", "sum"), n_tx=("kg", "size")).reset_index()
        parts.append(g)
        st.update({"src": src, "month": month, "rows_key_union_state": len(g)})
        log.append(st)
        print(f"  {month}: 원행 {st['rows_raw']:,} → 집계 {len(g):,}", flush=True)
    long = pd.concat(parts, ignore_index=True)
    # 같은 키가 두 파일에 걸칠 수 있어(월 경계 등) 다시 합산
    long = long.groupby(KEY + ["union_code", "sg"], sort=False)[["kg", "sales", "n_tx"]].sum().reset_index()
    nm = {c: tx.collapse_names(names[c], c, n) for c, n in NAME_COLS}
    return long, nm, pd.concat(pairs).drop_duplicates(), log, pd.concat(excl, ignore_index=True)


def wide(long: pd.DataFrame) -> pd.DataFrame:
    tot = long.groupby(KEY)[["kg", "sales", "n_tx"]].sum()
    tot.columns = ["kg_total", "sales_total", "n_tx_total"]
    by = long.pivot_table(index=KEY, columns="sg", values=["kg", "sales"], aggfunc="sum")
    by.columns = [f"{v}_{g}" for v, g in by.columns]
    out = tot.join(by).reset_index()
    for g in GROUPS:
        for v in ("kg", "sales"):
            c = f"{v}_{g}"
            if c not in out:
                out[c] = np.nan
    out["price_kg_total"] = np.where(out.kg_total > 0, out.sales_total / out.kg_total, np.nan)
    for g in GROUPS:
        kg, sa = out[f"kg_{g}"], out[f"sales_{g}"]
        out[f"price_kg_{g}"] = np.where(kg > 0, sa / kg, np.nan)
    return out


def agg_check(panel: pd.DataFrame, split: pd.Timestamp, excl: pd.DataFrame) -> dict:
    """2019–2022: 일별 거래 합산값과 집계 파일 값을 같은 키로 비교.
    숫자로 못 바꾼 값이 있는 키는 값을 결측으로 두어 파싱 실패 키와 비교 가능 키를 나눈다 (Codex 리뷰 L4).
    excl: 단가 계산에서 뺀 중량·금액 ≤ 0 거래 (2019–2022). 되돌려 더한 값으로도 비교한다 (#18)."""
    parts = []
    last = (split - pd.Timedelta(days=1)).strftime("%Y%m%d")
    for src, month, df in wr.iter_months(AGG, list(AGG_COLS), until=last):
        df = df.rename(columns=AGG_COLS)
        df = df[pd.to_datetime(df.date, format="%Y-%m-%d") < split]
        if df.empty:
            continue
        df["kg"], df["sales"] = tx.num(df["kg"]), tx.num(df["sales"])
        df["bad"] = df[["kg", "sales"]].isna().any(axis=1)
        parts.append(df.groupby(KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), bad=("bad", "any")).reset_index())
    a = pd.concat(parts)
    a = a.groupby(KEY).agg(kg=("kg", "sum"), sales=("sales", "sum"), bad=("bad", "any")).reset_index()
    a.loc[a.bad, ["kg", "sales"]] = np.nan  # 파싱 실패가 있는 키는 값을 0으로 만들지 않고 결측으로 둔다
    a["date"] = pd.to_datetime(a["date"])
    p = panel[panel.date < split][KEY + ["kg_total", "sales_total"]]
    m = p.merge(a, on=KEY, how="outer", indicator=True, validate="one_to_one")
    both = m[m._merge == "both"]
    ok = both[~both.bad.astype(bool)].copy()
    eq = lambda a, b: np.isclose(a, b, rtol=1e-6, atol=0.5)
    ex = excl.groupby(KEY)[["kg", "sales"]].sum().add_suffix("_excl")
    ok = ok.join(ex, on=KEY)
    ok["has_excl"] = ok.kg_excl.notna()
    ok[["kg_excl", "sales_excl"]] = ok[["kg_excl", "sales_excl"]].fillna(0)
    mism = ~(eq(ok.kg_total, ok.kg) & eq(ok.sales_total, ok.sales))
    back = eq(ok.kg_total + ok.kg_excl, ok.kg) & eq(ok.sales_total + ok.sales_excl, ok.sales)
    return {
        "keys_daily": len(p), "keys_agg": len(a),
        "only_daily": int((m._merge == "left_only").sum()), "only_agg": int((m._merge == "right_only").sum()),
        "both": len(both), "both_agg_parse_fail": int(both.bad.astype(bool).sum()), "both_comparable": len(ok),
        "kg_equal_share": float(np.isclose(ok.kg_total, ok.kg, rtol=1e-6, atol=0.5).mean()),
        "sales_equal_share": float(np.isclose(ok.sales_total, ok.sales, rtol=1e-6, atol=0.5).mean()),
        "kg_sum_ratio": float(ok.kg_total.sum() / ok.kg.sum()),
        "sales_sum_ratio": float(ok.sales_total.sum() / ok.sales.sum()),
        "keys_with_excluded_tx": int(ok.has_excl.sum()),
        "mismatch_keys": int(mism.sum()),
        "mismatch_keys_without_excluded_tx": int((mism & ~ok.has_excl).sum()),
        "equal_share_after_adding_back_excluded": float(back.mean()),
    }


def main() -> None:
    split = split_date()
    print("일별 위판 파일 읽기:")
    long, nm, pairs, log, excl = build_daily()
    excl.to_csv(path("interim") / "nonpositive_tx_2019_2022.csv", index=False, encoding="utf-8-sig")

    # 2019–2022 코드표
    cb = {c: tx.codebook(nm[c], c, n) for c, n in NAME_COLS}
    union_cb = cb["union_code"]

    # 거래 시점 산지조합코드 → 키별 조합코드와 부산 표시
    uk = long.groupby(KEY).union_code.agg(lambda s: "|".join(sorted(set(s)))).rename("union_code").reset_index()
    flags = pd.DataFrame([(u, *tx.busan_basis(u, union_cb)) for u in uk.union_code.unique()],
                         columns=["union_code", "is_busan_region", "busan_region_basis"])
    uk = uk.merge(flags, on="union_code", how="left", validate="many_to_one")
    uk["union_name"] = uk.union_code.map(
        lambda u: "|".join(union_cb.union_name.get(x, "") for x in u.split("|")) if all(
            x in union_cb.index for x in u.split("|")) else np.nan)

    panel = wide(long)
    n0 = len(panel)
    panel = panel.merge(uk, on=KEY, how="left", validate="one_to_one")
    for c, n in [("market_code", "market_name"), ("species_code", "species_name")]:
        panel = panel.merge(cb[c][[n, f"{c}_n_names"]], left_on=c, right_index=True, how="left",
                            validate="many_to_one")
    assert len(panel) == n0
    panel["sample"] = np.where(panel.date < split, "discovery", "confirm")
    first = KEY + ["sample", "market_name", "union_code", "union_name", "is_busan_region", "busan_region_basis",
                   "species_name"]
    panel = panel[first + [c for c in panel.columns if c not in first]].sort_values(KEY).reset_index(drop=True)

    dup = int(panel.duplicated(KEY).sum())
    assert dup == 0, f"키 중복 {dup}"
    empty_key = int((panel[KEY[1:]] == "").any(axis=1).sum())
    assert empty_key == 0, f"빈 키 {empty_key}"
    out = path("final")
    out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out / "panel_price.parquet", index=False)

    # 2019–2022 위판장 목록 (조합은 2019–2022 거래의 조합코드)
    lst = pairs.groupby("market_code").union_code.agg(lambda s: "|".join(sorted(set(s)))).reset_index()
    lst[["is_busan_region", "busan_region_basis"]] = [tx.busan_basis(u, union_cb) for u in lst.union_code]
    lst["market_name"] = lst.market_code.map(cb["market_code"].market_name)
    lst["union_name"] = lst.union_code.map(lambda u: "|".join(union_cb.union_name[x] for x in u.split("|")))
    lst = lst[["market_code", "market_name", "union_code", "union_name", "is_busan_region", "busan_region_basis"]]
    lst = lst.sort_values(["is_busan_region", "market_code"])
    lst.to_csv(path("interim") / "busan_region_markets.csv", index=False, encoding="utf-8-sig")

    newc = pd.concat([tx.new_codes(nm[c], c, n, c) for c, n in NAME_COLS], ignore_index=True)
    newc.to_csv(path("interim") / "confirm_new_codes_price.csv", index=False, encoding="utf-8-sig")
    lg = pd.DataFrame(log)
    lead = ["src", "month"]
    lg[lead + [c for c in lg.columns if c not in lead]].to_csv(
        path("interim") / "panel_price_build_log.csv", index=False, encoding="utf-8-sig")

    disc = panel[panel["sample"] == "discovery"]
    s = lg.sum(numeric_only=True)
    print(f"\npanel_price: 행 {len(panel):,} (2019–2022 {len(disc):,} / 2023~ {len(panel) - len(disc):,}), "
          f"키 중복 {dup}, 빈 키 {empty_key}")
    print("  거래 행 수 (2019–2022 / 2023~): "
          f"기간 안 {int(s.rows_in_period_disc):,} / {int(s.rows_in_period_conf):,} · "
          f"숫자 오류 제외 {int(s.rows_bad_num_disc)} / {int(s.rows_bad_num_conf)} · "
          f"빈 어종코드 제외 {int(s.rows_empty_species_disc)} / {int(s.rows_empty_species_conf)} · "
          f"중량·금액 ≤ 0 제외 {int(s.rows_nonpos_disc)} / {int(s.rows_nonpos_conf)} · "
          f"남은 행 {int(s.rows_kept_disc):,} / {int(s.rows_kept_conf):,}")
    print(f"  [2019–2022] n_tx_total 합 {int(disc.n_tx_total.sum()):,} (= 남은 행)")
    print(f"  중량·금액 ≤ 0 제외 (#18, 2019–2022 / 2023~): {int(s.rows_nonpos_disc)} / {int(s.rows_nonpos_conf)} · "
          f"[2019–2022] 내역: 음수 중량·금액 {int(s.disc_nonpos_neg_kg_or_sales)}, "
          f"중량>0·금액 0 {int(s.disc_nonpos_zero_sales_pos_kg)}, 중량 0 {int(s.disc_nonpos_zero_kg)}")
    print("  [2019–2022] 코드 형식 오류: " + ", ".join(f"{c} {int(s[f'disc_bad_format_{c}'])}" for c in tx.FORMAT))
    print(f"  2023 이후 새 코드 목록 confirm_new_codes_price.csv: {len(newc)}행 (내용은 출력하지 않음)")
    print(f"  [2019–2022] 날짜 {disc.date.nunique()} · 위판장 {disc.market_code.nunique()} · 어종 {disc.species_code.nunique()}"
          f" · 부산 지역 위판장 Y {(lst.is_busan_region == 'Y').sum()}")
    print(f"  [2019–2022] 조합코드가 둘 이상인 키 {int(disc.union_code.str.contains('|', regex=False).sum())}, "
          f"이름 없는 키(코드표 밖) {int(disc[['market_name', 'species_name', 'union_name']].isna().any(axis=1).sum())}")
    print("\n부산 지역 Y 위판장과 업종별 수협 위판장 (2019–2022):")
    show = lst[(lst.is_busan_region == "Y") | lst.busan_region_basis.str.startswith("업종별")]
    print(show.to_string(index=False))
    print(f"  [2019–2022] 이름이 여러 개인 코드: 위판장 {int((cb['market_code'].market_code_n_names > 1).sum())}, "
          f"어종 {int((cb['species_code'].species_code_n_names > 1).sum())}")
    print(f"  [2019–2022] kg_total ≤ 0 인 행 {int((disc.kg_total <= 0).sum())}, "
          f"sales_total ≤ 0 인 행 {int((disc.sales_total <= 0).sum())}")
    print("\n집계 파일(15102794) 대조 [2019–2022]:")
    for k, v in agg_check(panel, split, excl).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
