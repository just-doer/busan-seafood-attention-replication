"""공통 유틸: 설정, 비밀값, 표본 분할 가드, API 호출 로그."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]

# 로그에 남기면 안 되는 쿼리 파라미터·헤더 이름 (소문자 비교)
_SECRET_NAMES = {"servicekey", "crtfc_key", "api_key", "apikey", "key", "x-naver-client-id", "x-naver-client-secret"}

# 파이프라인이 요구하는 키. (네이버는 API 대신 웹 엑셀을 쓰므로 필수 아님)
REQUIRED_ENV_KEYS = ["DATA_GO_KR_KEY", "OPENDART_KEY"]
# 로그·출력에서 값을 지울 대상 (.env에 남아 있을 수 있는 키 포함)
ENV_KEYS = REQUIRED_ENV_KEYS + ["NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(name: str) -> Path:
    """config.yaml의 paths 항목을 절대 경로로."""
    p = ROOT / load_config()["paths"][name]
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)


def get_secret(name: str) -> str:
    """키 값을 돌려준다. 없으면 이름만 담아 예외를 낸다 (값은 절대 출력하지 않음)."""
    load_env()
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"{name} 이(가) .env에 없거나 비어 있습니다.")
    return val


def env_status(names: list[str] = REQUIRED_ENV_KEYS) -> dict[str, str]:
    """각 키가 set/empty/missing인지만 돌려준다."""
    load_env()
    out = {}
    for n in names:
        if n not in os.environ:
            out[n] = "missing"
        elif not os.environ[n].strip():
            out[n] = "empty"
        else:
            out[n] = "set"
    return out


# ---------- 확인 표본 잠금 ----------

def split_date():
    import pandas as pd

    return pd.Timestamp(load_config()["split"]["date"])


def discovery_only(df, date_col: str):
    """발견 표본(split 날짜 미만)만 남긴다. 기술통계·분석 전에 반드시 거친다."""
    import pandas as pd

    d = pd.to_datetime(df[date_col])
    out = df.loc[d < split_date()].copy()
    assert (pd.to_datetime(out[date_col]) < split_date()).all()
    return out


# ---------- API 호출 로그 ----------

def redact_url(url: str) -> str:
    parts = urlsplit(url)
    q = [(k, "REDACTED" if k.lower() in _SECRET_NAMES else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit(parts._replace(query=urlencode(q)))


def redact_text(text: str) -> str:
    """응답 본문 등 임의 문자열에서 .env 키 값이 보이면 지운다."""
    load_env()
    for n in ENV_KEYS:
        v = os.environ.get(n, "").strip()
        if v:
            text = text.replace(v, "REDACTED")
    return re.sub(r"(?i)(servicekey=)[^&\s\"']+", r"\1REDACTED", text)


def log_api_call(source: str, url: str, status: int | None, note: str = "", **extra) -> None:
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "url": redact_url(url),
        "status": status,
        "note": redact_text(note),
        **extra,
    }
    with open(path("logs") / "api_calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
