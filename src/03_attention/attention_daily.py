"""03_attention: 일별 관심 지표 결합 (data/final/attention_daily.parquet).

입력:
  - data/final/attention_news_daily.parquet (python -m src.03_attention.news_daily): 빅카인즈 일별 기사 수
    (뉴스 주 지표는 config attention.bigkinds.main_count = n_news_analysis, open_issues #19)
  - data/interim/naver/search_main_{discovery,full}.parquet (python -m src.01_collect.naver_datalab):
    네이버 데이터랩 주 관심 지표 '처리수관심' (세 단어를 한 주제어로 묶은 조회, open_issues #13)
결합: period.start ~ period.end 모든 달력일에 date로 왼쪽 결합 (키 date, 행 2,557).
  - search_main_disc: discovery 파일 ratio (2019–2022 단독 정규화). 2023 이후는 비어 있음. **발견 단계는 이 열만 쓴다.**
  - search_main_full: full 파일 ratio (2019–2025 정규화). 2019–2022 값도 2023 이후 최댓값으로 척도가 정해지므로
    04_split·H4+ 커밋 전에는 쓰지 않는다 (확인 표본 잠금).
점검: 2019–2022만. 2023 이후는 행 수와 시작일·종료일만 출력한다.
실행: python -m src.03_attention.attention_daily
"""
from __future__ import annotations

import pandas as pd

from src.common import load_config, path, split_date

MAIN_GROUP = "처리수관심"


def naver(window: str) -> pd.DataFrame:
    n = pd.read_parquet(path("interim") / "naver" / f"search_main_{window}.parquet")
    assert set(n.group) == {MAIN_GROUP}, f"{window}: 그룹이 {MAIN_GROUP} 하나가 아님"
    assert (n.series == "main").all() and (n.window == window).all()
    assert not n.date.duplicated().any(), f"{window}: 날짜 중복"
    return n[["date", "ratio"]].rename(columns={"ratio": f"search_main_{'disc' if window == 'discovery' else 'full'}"})


def main() -> None:
    cfg = load_config()
    per, mc = cfg["period"], cfg["attention"]["bigkinds"]["main_count"]
    split = split_date()
    news = pd.read_parquet(path("final") / "attention_news_daily.parquet")
    cal = pd.date_range(per["start"], per["end"], freq="D")
    assert news.date.tolist() == list(cal), "뉴스 일별 패널이 연구 기간 달력일과 다름"

    nd, nf = naver("discovery"), naver("full")
    disc_cal = pd.date_range(per["start"], split - pd.Timedelta(days=1), freq="D")
    assert nd.date.tolist() == list(disc_cal), "discovery 파일 날짜가 2019–2022 달력일과 다름"
    assert sorted(nf.date) == list(cal), "full 파일 날짜가 연구 기간 달력일과 다름"

    d = news.merge(nd, on="date", how="left", validate="one_to_one").merge(nf, on="date", how="left",
                                                                            validate="one_to_one")
    assert len(d) == len(cal) and not d.date.duplicated().any()
    assert d.loc[d.date >= split, "search_main_disc"].isna().all()
    d.to_parquet(path("final") / "attention_daily.parquet", index=False)

    dd, dc = d[d["sample"] == "discovery"], d[d["sample"] == "confirm"]
    print(f"attention_daily: 행 {len(d):,} (2019–2022 {len(dd):,} / 2023~ {len(dc):,}), 키(date) 중복 0, 열 {list(d.columns)}")
    print(f"  2023~: {dc.date.min().date()} ~ {dc.date.max().date()}")
    print(f"  [2019–2022] 결측: {mc} {int(dd[mc].isna().sum())}, n_news {int(dd.n_news.isna().sum())}, search_main_disc {int(dd.search_main_disc.isna().sum())}, "
          f"search_main_full {int(dd.search_main_full.isna().sum())}")
    print(f"  [2019–2022] search_main_disc 최댓값 {dd.search_main_disc.max():.1f} ({dd.loc[dd.search_main_disc.idxmax(), 'date'].date()}), "
          f"0인 날 {int((dd.search_main_disc == 0).sum())}; 뉴스({mc}) 최다일 {dd.loc[dd[mc].idxmax(), 'date'].date()}")
    for c in (mc, "n_news"):
        print(f"  [2019–2022] 일별 상관 ({c}, search_main_disc): Pearson {dd[c].corr(dd.search_main_disc):.3f}, "
              f"Spearman {dd[c].corr(dd.search_main_disc, method='spearman'):.3f}")
    # 요일 구성 점검: 주말에 기사 0이 몰리는지
    wk = dd.assign(wd=dd.date.dt.dayofweek >= 5).groupby("wd").agg(days=(mc, "size"), zero=(mc, lambda s: int((s == 0).sum())))
    print(f"  [2019–2022] 뉴스({mc}) 0인 날: 평일 {int(wk.loc[False, 'zero'])}/{int(wk.loc[False, 'days'])}, "
          f"주말 {int(wk.loc[True, 'zero'])}/{int(wk.loc[True, 'days'])}")


if __name__ == "__main__":
    main()
