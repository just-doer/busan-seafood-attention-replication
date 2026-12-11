"""09_exploratory 공용 (TASK_09). 모두 사전등록에 없던 탐색적 분석이다. 판정표(확인 단계 T32, H1–H6)는 바꾸지 않는다.

데이터는 src/loader.py의 load()·load_confirm()(읽기 전 해시 검사)로만 읽는다. 06·07의 정의·함수를 그대로 가져다 쓴다.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from src.common import ROOT, load_config, split_date

c = importlib.import_module("src.06_confirm.common")
rc = importlib.import_module("src.07_robust.common")
CFG = load_config()
OUT = ROOT / CFG["paths"]["exploratory_out"]
NOTE = "탐색적(사전등록 없음): 판정표 H1–H6 불변"


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df.insert(0, "analysis_status", NOTE)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def panel_fe(x: pd.DataFrame, y: str, regs: list[str], controls: tuple[str, ...] = ("vol_shock",)):
    """06 panel_fe와 같은 모형(계열 FE, 월·요일 더미, 계열·날짜 이중 군집)에서 통제변수만 고를 수 있게 한 것.
    controls=("vol_shock",)이면 06 panel_fe와 같다."""
    from linearmodels.panel import PanelOLS

    d = x.set_index(["series", "date"])
    md = pd.get_dummies(d.month, prefix="m", drop_first=True, dtype=float)
    dd = pd.get_dummies(d.dow, prefix="dow", drop_first=True, dtype=float)
    X = pd.concat([d[regs + list(controls)], md, dd], axis=1)
    Xd = (X - X.groupby(level=0).transform("mean")).to_numpy()
    keep, dropped = [], []
    for j, col in enumerate(X.columns):
        if np.linalg.matrix_rank(Xd[:, keep + [j]], tol=1e-8 * max(1, len(Xd))) == len(keep) + 1:
            keep.append(j)
        else:
            dropped.append(col)
    assert not [col for col in dropped if col in regs], f"관심 열이 선형 종속: {dropped}"
    res = PanelOLS(d[y], X.iloc[:, keep], entity_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)
    res.dropped_collinear = dropped
    return res


def discovery_attention() -> tuple[pd.DataFrame, pd.Series]:
    a = c.load("attention_daily", columns=["date"] + c.ATT).sort_values("date").reset_index(drop=True)
    return a, a[c.ATT].std()


def discovery_event_window(dates: pd.Series) -> np.ndarray:
    """발견 표본의 사건(inputs/events.csv 중 분할일 전, 즉 E1 2021-04-13) ±config confirm.event_window_days 달력일."""
    ev = pd.to_datetime(pd.read_csv(ROOT / "inputs" / "events.csv").date)
    ev = ev[ev < split_date()]
    m = np.zeros(len(dates), dtype=bool)
    for e in ev:
        m |= ((dates >= e - pd.Timedelta(days=c.WIN)) & (dates <= e + pd.Timedelta(days=c.WIN))).to_numpy()
    return m
