"""04_split: 분석용 패널을 발견용·확인용 파일로 나누고 확인용 파일 해시를 기록한다 (CLAUDE.md 규칙 1).

입력: data/final/*.parquet (02_build·03_attention 산출, 모두 `sample` 열이 있음)
출력:
  - data/final/discovery/<이름>.parquet : sample == 'discovery' (2019–2022) 행
  - data/final/confirm/<이름>.parquet   : sample == 'confirm'   (2023–2025) 행
  - logs/confirm_hash.txt               : 확인용 파일 전부의 SHA-256, 행 수 (git으로 관리)
나누는 기준은 각 패널의 `sample` 열이다 (날짜 < config split.date → discovery). 주간 패널은 2022-12-26 주가
`sample`로 이미 두 행으로 나뉘어 있다.
날짜 없는 고정 표(STATIC_DISCOVERY, 예: FY2021 기업 재무)는 발견용 폴더에만 복사하고 해시 대상이 아니다.
발견용 attention_daily에서는 `search_main_full`을 뺀다 (2019–2025 정규화라 2019–2022 값도 2023 이후 최댓값에 따라
척도가 정해짐, 데이터 사전 §8.3). 확인용 파일에는 그대로 둔다.

잠금: 확인용 파일은 쓰기만 하고 내용을 출력하지 않는다. 출력은 행 수와 해시뿐이다.
  logs/confirm_hash.txt가 이미 있으면 확인용 파일을 **다시 쓰지 않는다** (발견용만 다시 쓴다). 기존 확인용 파일이
  기록된 해시와 같은지만 검사하고, 다르면 멈춘다. 확인용 파일을 다시 쓰고 해시를 새로 기록하는 것은 --rehash
  (연구자 지시가 있을 때만). parquet 파일에는 만든 pyarrow 버전이 들어가므로, 환경이 바뀌면 내용이 같아도 해시가 달라진다.
  고정 대상 환경은 .venv (requirements-lock.txt).
발견 단계 코드는 src/loader.py(공용 로더)로 data/final/discovery/만 읽는다.
실행: python -m src.04_split.split [--rehash]
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import date

import pandas as pd

from src.common import ROOT, load_config, path, split_date

DROP_FROM_DISCOVERY = {"attention_daily": ["search_main_full"]}
DATE_COL = {"panel_species_weekly_region": "week_start"}
# 날짜 없는 고정 표 (2023 이전 정보만 담음): 발견용 폴더에만 복사, 확인용·해시 대상 아님
STATIC_DISCOVERY = {"firm_chars_fy2021"}


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_hash_file(p) -> dict[str, str]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            h, _rows, rel = line.split("  ")
            out[rel] = h
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehash", action="store_true", help="확인용 해시가 바뀌어도 다시 기록 (연구자 지시가 있을 때만)")
    args = ap.parse_args()
    split = split_date()
    final = path("final")
    ddir, cdir = final / "discovery", final / "confirm"
    ddir.mkdir(exist_ok=True)
    cdir.mkdir(exist_ok=True)
    panels = sorted(final.glob("*.parquet"))
    assert panels, "data/final/*.parquet 없음"
    hf = path("logs") / "confirm_hash.txt"
    frozen = hf.exists() and not args.rehash  # 해시가 기록된 뒤에는 확인용 파일을 다시 쓰지 않는다

    rows = []
    for p in panels:
        name = p.stem
        df = pd.read_parquet(p)
        if name in STATIC_DISCOVERY:
            assert "sample" not in df.columns and "date" not in df.columns, f"{name}: 고정 표가 아님"
            df.to_parquet(ddir / f"{name}.parquet", index=False)
            print(f"{name}: 고정 표 {len(df)}행 → 발견용 폴더에만 복사")
            continue
        assert "sample" in df.columns, f"{name}: sample 열 없음"
        assert set(df["sample"].unique()) <= {"discovery", "confirm"}, f"{name}: sample 값 이상"
        dcol = DATE_COL.get(name, "date")
        disc = df[df["sample"] == "discovery"].drop(columns=DROP_FROM_DISCOVERY.get(name, []))
        conf = df[df["sample"] == "confirm"]
        assert len(disc) + len(conf) == len(df)
        if dcol == "date":  # 발견용은 날짜 경계를 검사한다 (확인용 값은 보지 않음)
            assert (disc[dcol] < split).all(), f"{name}: 발견용에 분할일 이후 날짜"
        disc.reset_index(drop=True).to_parquet(ddir / f"{name}.parquet", index=False)
        if not frozen:
            conf.reset_index(drop=True).to_parquet(cdir / f"{name}.parquet", index=False)
        rows.append({"panel": name, "rows_total": len(df), "rows_discovery": len(disc), "rows_confirm": len(conf),
                     "dropped_cols_discovery": ",".join(DROP_FROM_DISCOVERY.get(name, [])),
                     "confirm_file": (cdir / f"{name}.parquet").relative_to(ROOT).as_posix()})

    new = {r["confirm_file"]: sha256(ROOT / r["confirm_file"]) for r in rows}
    if frozen:
        old = read_hash_file(hf)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if diff:
            raise SystemExit(f"확인용 파일 해시가 logs/confirm_hash.txt와 다름: {diff} (연구자 확인 필요)")
        print("logs/confirm_hash.txt: 확인용 파일은 다시 쓰지 않음, 기존 해시와 모두 같음")
    else:
        lines = [f"# 확인 표본 파일 SHA-256 (python -m src.04_split.split, {date.today().isoformat()})",
                 f"# split.date = {load_config()['split']['date']}; 형식: sha256  행수  경로",
                 "# 이 파일은 docs/hypotheses_H4plus.md 커밋 전까지 확인용 파일이 바뀌지 않았음을 검증하는 데 쓴다 (CLAUDE.md 규칙 1)"]
        lines += [f"{new[r['confirm_file']]}  {r['rows_confirm']}  {r['confirm_file']}" for r in rows]
        hf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"logs/confirm_hash.txt 기록: 파일 {len(rows)}개")

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t[["panel", "rows_total", "rows_discovery", "rows_confirm", "dropped_cols_discovery"]].to_string(index=False))
    for r in rows:
        print(f"  {new[r['confirm_file']]}  {r['confirm_file']}")


if __name__ == "__main__":
    main()
