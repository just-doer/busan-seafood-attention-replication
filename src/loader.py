"""공용 로더: 발견 단계(05) 코드는 이 모듈로만 데이터를 읽는다 (CLAUDE.md).

- load(name): data/final/discovery/<name>.parquet 만 읽는다. 읽은 뒤 sample == 'discovery', 날짜 < split.date 를 검사한다.
- data/final/confirm/ 아래 파일이나 그 밖 경로를 읽으려 하면 ConfirmLockedError / PermissionError 를 낸다.
- verify_confirm_hash(): 확인용 파일의 SHA-256이 logs/confirm_hash.txt와 같은지 검사한다 (파일 바이트만 읽고 내용은 열지 않음).
- load_confirm(name): 확인 단계(06) 전용. 읽기 전에 그 파일의 SHA-256을 logs/confirm_hash.txt와 비교하고,
  다르거나 해시 기록이 없으면 ConfirmHashError로 멈춘다. 읽은 뒤 sample == 'confirm', 날짜 ≥ split.date 를 검사한다.
  사전등록(docs/hypotheses_H4plus.md 커밋 17dff1c, OSF 6cg8k) 뒤 연구자 지시(TASK_06, 2026-12-10)로 추가.

사용:
    from src.loader import load, list_panels
    df = load("panel_species_daily", columns=["date", "species_code", "price_kg"])
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from src.common import ROOT, load_config, split_date

_NAME = re.compile(r"[A-Za-z0-9_]+")


class ConfirmLockedError(PermissionError):
    """확인 표본(data/final/confirm/)을 읽으려 할 때."""


def _final() -> Path:
    return (ROOT / load_config()["paths"]["final"]).resolve()


def discovery_dir() -> Path:
    return _final() / "discovery"


def confirm_dir() -> Path:
    return _final() / "confirm"


def _check_path(p: Path) -> Path:
    p = Path(p).resolve()
    if p.is_relative_to(confirm_dir()):
        raise ConfirmLockedError(f"확인 표본은 잠겨 있다 (CLAUDE.md 규칙 1): {p.relative_to(ROOT)}")
    if p.parent != discovery_dir():
        raise PermissionError(f"공용 로더는 data/final/discovery/ 파일만 읽는다: {p}")
    return p


def list_panels() -> list[str]:
    return sorted(p.stem for p in discovery_dir().glob("*.parquet"))


def load_path(p, columns: list[str] | None = None) -> pd.DataFrame:
    p = _check_path(p)
    df = pd.read_parquet(p, columns=columns)
    if "sample" in df.columns:
        assert (df["sample"] == "discovery").all(), f"{p.name}: discovery 아닌 행"
    if "date" in df.columns:  # 주간 패널(week_start)은 sample 열로 검사한다
        assert (pd.to_datetime(df["date"]) < split_date()).all(), f"{p.name}: 분할일 이후 날짜"
    return df


def load(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """발견용 패널을 이름으로 읽는다 (예: 'panel_price', 'attention_daily')."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise PermissionError(f"패널 이름은 영문·숫자·밑줄만: {name!r} (경로를 넘기지 않는다)")
    p = discovery_dir() / f"{name}.parquet"
    if not p.exists():
        if (confirm_dir() / f"{name}.parquet").exists():
            raise ConfirmLockedError(f"{name}: 발견용 파일이 없다 (확인용은 잠김)")
        raise FileNotFoundError(f"{name}: data/final/discovery/에 없음. 있는 패널: {list_panels()}")
    return load_path(p, columns=columns)


def verify_confirm_hash() -> dict[str, bool]:
    """logs/confirm_hash.txt의 해시와 확인용 파일의 현재 해시를 비교한다. 다르면 AssertionError."""
    hf = ROOT / load_config()["paths"]["logs"] / "confirm_hash.txt"
    out = {}
    for line in hf.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        h, _rows, rel = line.split("  ")
        b = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        out[rel] = b == h
    assert all(out.values()), f"확인용 파일 해시 불일치: {[k for k, v in out.items() if not v]}"
    return out


class ConfirmHashError(RuntimeError):
    """확인용 파일의 현재 해시가 logs/confirm_hash.txt 기록과 다를 때 (파일이 바뀜)."""


def _recorded_hashes() -> dict[str, str]:
    hf = ROOT / load_config()["paths"]["logs"] / "confirm_hash.txt"
    out = {}
    for line in hf.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            h, _rows, rel = line.split("  ")
            out[rel] = h
    return out


def load_confirm(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """확인용 패널을 이름으로 읽는다 (06 단계 전용). 읽기 전에 해시를 검사하고, 다르면 멈춘다."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise PermissionError(f"패널 이름은 영문·숫자·밑줄만: {name!r} (경로를 넘기지 않는다)")
    p = confirm_dir() / f"{name}.parquet"
    rel = p.relative_to(ROOT.resolve()).as_posix()
    rec = _recorded_hashes()
    if rel not in rec:
        raise ConfirmHashError(f"{rel}: logs/confirm_hash.txt에 해시 기록이 없다 (읽지 않음)")
    cur = hashlib.sha256(p.read_bytes()).hexdigest()
    if cur != rec[rel]:
        raise ConfirmHashError(f"{rel}: 해시 불일치 — 기록 {rec[rel][:12]}…, 현재 {cur[:12]}… (읽지 않고 멈춤)")
    df = pd.read_parquet(p, columns=columns)
    if "sample" in df.columns:
        assert (df["sample"] == "confirm").all(), f"{p.name}: confirm 아닌 행"
    if "date" in df.columns:
        assert (pd.to_datetime(df["date"]) >= split_date()).all(), f"{p.name}: 분할일 이전 날짜"
    return df
