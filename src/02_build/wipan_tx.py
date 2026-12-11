"""02_build: 위판 거래 행 정리와 발견 기간 코드표 (panel_price, panel_species 공용).

Codex 리뷰(logs/codex_review_02.md) 반영:
- H1: 코드표(이름, 이름 개수, 조합명)는 2019–2022 행으로만 만든다. 2023 이후 행에는 그 코드표를 적용만 하고,
      코드표에 없는 코드(2023 이후 새 코드)는 이름을 비우고 별도 목록(confirm_new_codes_*.csv)으로 뺀다.
      부산 지역 표시는 거래 시점의 산지조합코드로 정한다 (위판장 단위로 전 기간 조합코드를 합치지 않음).
- M1: 어종코드가 빈 거래 행은 뺀다. 표본별 개수를 빌드 로그에 남긴다.
- L1: 기간 비교는 파싱한 날짜로 한다 (wipan_read는 YYYY-MM-DD 자리수까지 검사).
- L5: 단계별 행 수(기간 안, 숫자 오류, 빈 어종코드, 남은 행)를 따로 기록한다.
- L6 / open_issues #18 (2026-12-10 연구자 결정): 중량 ≤ 0 또는 금액 ≤ 0 인 거래 행은 단가 계산에서 뺀다.
      단가 = 금액 합 ÷ 중량 합이므로 이 행은 패널의 중량·금액·거래 수 합에서도 빠진다.
      표본별 제외 개수(rows_nonpos_*)와 2019–2022 내역(음수, 금액 0, 중량 0)을 빌드 로그에 남긴다.
"""
from __future__ import annotations

import pandas as pd

BUSAN_UNION = {"374": "산지조합 374 부산시수산업협동조합",
               "355": "산지조합 355 기장수산업협동조합"}
SECTOR_UNION_PAT = r"근해통발|멸치권현망|잠수기"  # 업종별 수협
FORMAT = {"species_code": r"[0-9A-Z]{6}", "market_code": r"\d{6}", "union_code": r"\d{3}"}


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")


def clean(df: pd.DataFrame, start: str, end: str, split: pd.Timestamp
          ) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """열 이름이 date, species_code, kg, sales (그 밖 market_code, union_code 선택)로 바뀐 거래 행을 정리한다.
    제외 순서: 숫자 아닌 중량·금액 → 빈 어종코드 → 중량 ≤ 0 또는 금액 ≤ 0 (open_issues #18).
    반환: (남은 행, 행 수 기록, 2019–2022의 중량·금액 ≤ 0 제외 행).
    표본별 제외 개수는 행 수만, 음수·0 내역과 형식 점검은 2019–2022만 센다."""
    st = {"rows_raw": len(df)}
    d = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].copy()
    df["date"] = d.loc[df.index]
    disc = df.date < split
    df["kg"], df["sales"] = num(df["kg"]), num(df["sales"])
    bad = df[["kg", "sales"]].isna().any(axis=1)
    empty = ~bad & (df.species_code == "")
    nonpos = ~bad & ~empty & ((df.kg <= 0) | (df.sales <= 0))
    for lab, m in [("disc", disc), ("conf", ~disc)]:
        st[f"rows_in_period_{lab}"] = int(m.sum())
        st[f"rows_bad_num_{lab}"] = int((bad & m).sum())
        st[f"rows_empty_species_{lab}"] = int((empty & m).sum())
        st[f"rows_nonpos_{lab}"] = int((nonpos & m).sum())
    n = nonpos & disc  # 아래 내역은 2019–2022만
    st["disc_nonpos_neg_kg_or_sales"] = int((n & ((df.kg < 0) | (df.sales < 0))).sum())
    st["disc_nonpos_zero_sales_pos_kg"] = int((n & (df.sales == 0) & (df.kg > 0)).sum())
    st["disc_nonpos_zero_kg"] = int((n & (df.kg == 0)).sum())
    excl_disc = df[n].copy()
    keep = ~bad & ~empty & ~nonpos
    k = keep & disc
    for c, pat in FORMAT.items():
        if c in df:
            st[f"disc_bad_format_{c}"] = int((k & ~df[c].str.fullmatch(pat)).sum())
    df = df[keep]
    st["rows_kept_disc"] = int((df.date < split).sum())
    st["rows_kept_conf"] = int((df.date >= split).sum())
    return df, st, excl_disc


def name_rows(df: pd.DataFrame, code: str, name: str, split: pd.Timestamp) -> pd.DataFrame:
    """(코드, 이름, disc) 별 거래 행 수. 월 파일마다 모았다가 collapse_names로 합친다."""
    g = df.groupby([code, name, df.date < split]).size().rename("n").reset_index()
    return g.rename(columns={"date": "disc"})


def collapse_names(parts: list[pd.DataFrame], code: str, name: str) -> pd.DataFrame:
    return pd.concat(parts, ignore_index=True).groupby([code, name, "disc"]).n.sum().reset_index()


def codebook(names: pd.DataFrame, code: str, name: str) -> pd.DataFrame:
    """2019–2022 행만으로 만든 코드표: 이름(여럿이면 '|'), 이름 개수, 최빈 이름."""
    dn = names[names.disc]
    cb = dn.groupby(code).agg(**{name: (name, lambda s: "|".join(sorted(set(s)))),
                                 f"{code}_n_names": (name, "nunique")})
    mode = dn.sort_values("n", ascending=False).drop_duplicates(code).set_index(code)[name]
    cb[f"{name}_mode"] = mode
    return cb


def new_codes(names: pd.DataFrame, code: str, name: str, kind: str) -> pd.DataFrame:
    """2023 이후 행에만 나오는 코드 (2019–2022 코드표에 없음) 목록. 저장만 하고 내용은 출력하지 않는다."""
    disc_codes = set(names[names.disc][code])
    c = names[~names.disc & ~names[code].isin(disc_codes)]
    out = c.groupby(code)[name].agg(lambda s: "|".join(sorted(set(s)))).reset_index()
    out.columns = ["code", "name_in_confirm"]
    out.insert(0, "kind", kind)
    return out


def busan_basis(union_codes: str, union_cb: pd.DataFrame) -> tuple[str, str]:
    """거래 시점 산지조합코드(여럿이면 '|')로 부산 지역 표시와 근거를 정한다.
    Y/N은 코드로만 정한다. 업종별 수협 문구는 2019–2022 조합명으로만 판정한다."""
    us = sorted(set(union_codes.split("|")))
    hit = [BUSAN_UNION[u] for u in us if u in BUSAN_UNION]
    if hit:
        return "Y", "; ".join(hit)
    known = [u for u in us if u in union_cb.index]
    if any(pd.Series(union_cb.loc[known, "union_name"]).str.contains(SECTOR_UNION_PAT)):
        return "N", "업종별 수협, 위판 장소 확인 불가"
    if len(known) < len(us):
        return "N", "산지조합 374·355 아님 (2019–2022 코드표에 없는 조합코드)"
    return "N", "산지조합 374·355 아님"
