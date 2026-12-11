"""00_audit: 커밋 전 공용 로더 우회 검사 (CLAUDE.md 절대 규칙 1).

src/05_*·06_*·07_*·08_*·09_* 아래 모든 .py 파일을 구문 트리(AST)로 읽어, src/loader.py를 거치지 않고 데이터를 직접 읽는 코드를 찾는다.
05는 load()만, 06·07·08·09는 load()·load_confirm()(읽기 전 해시 검사)만 쓴다.
걸리는 것:
  ① parquet·열 저장 형식 라이브러리 import: pyarrow, fastparquet, polars, duckdb
  ② 직접 읽기 함수 호출: read_parquet, read_table, ParquetFile, ParquetDataset, read_feather, read_orc, read_pickle, read_hdf
  ③ data/final 경로: 'final' 경로 조각이 든 문자열 (예: "data/final", "final\\x"), path("final") 호출,
     loader 내부 경로 함수(discovery_dir, confirm_dir, load_path) 사용
  ④ 확인 표본 경로: 'confirm' 이 든 경로 문자열 (슬래시·역슬래시·.parquet 와 함께 쓰인 것)
하나라도 걸리면 파일·줄·이유를 출력하고 종료 코드 1. 검사할 폴더가 없으면 통과(0).
05 코드는 `from src.loader import load` 후 load("<패널 이름>")으로만 읽는다.
06 코드는 load()와 load_confirm("<패널 이름>")으로만 읽는다 (05 폴더에서 load_confirm을 쓰면 실패).

실행: python -m src.00_audit.loader_guard [--root <검사할 폴더>]   (secret_scan과 함께 커밋 전에 돌린다)
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

from src.common import ROOT

BAD_MODULES = {"pyarrow", "fastparquet", "polars", "duckdb"}
BAD_CALLS = {"read_parquet", "read_table", "ParquetFile", "ParquetDataset", "read_feather", "read_orc",
             "read_pickle", "read_hdf"}
BAD_LOADER_ATTRS = {"discovery_dir", "confirm_dir", "load_path", "_check_path"}
FINAL_PAT = re.compile(r"(^|[/\\])final([/\\]|$)")
CONFIRM_PAT = re.compile(r"confirm[^\s]*\.(parquet|csv)|[/\\]confirm([/\\]|$)", re.I)


def check_file(p: Path, stage: str = "05") -> list[tuple[int, str]]:
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in BAD_MODULES:
                    out.append((n.lineno, f"import {a.name}"))
        elif isinstance(n, ast.ImportFrom):
            mod = (n.module or "").split(".")[0]
            if mod in BAD_MODULES:
                out.append((n.lineno, f"from {n.module} import ..."))
            if n.module == "src.loader":
                for a in n.names:
                    if a.name in BAD_LOADER_ATTRS or a.name == "*" or (a.name == "load_confirm" and stage == "05"):
                        out.append((n.lineno, f"from src.loader import {a.name} (05는 load, 06은 load·load_confirm만)"))
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in BAD_CALLS:
                out.append((n.lineno, f"직접 읽기 {name}()"))
            if name == "path" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "final":
                out.append((n.lineno, 'path("final")'))
        elif isinstance(n, ast.Attribute) and (n.attr in BAD_LOADER_ATTRS or (n.attr == "load_confirm" and stage == "05")):
            out.append((n.lineno, f"loader.{n.attr} (load만 쓴다)"))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            v = n.value
            if FINAL_PAT.search(v) and len(v) < 300:
                out.append((n.lineno, f"data/final 경로 문자열 {v[:60]!r}"))
            if CONFIRM_PAT.search(v) and len(v) < 300:
                out.append((n.lineno, f"확인 표본 경로 문자열 {v[:60]!r}"))
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "src"), help="검사할 src 폴더 (기본: 저장소 src/)")
    args = ap.parse_args()
    root = Path(args.root)
    dirs = sorted(d for pat in ("05_*", "06_*", "07_*", "08_*", "09_*") for d in root.glob(pat) if d.is_dir())
    files = sorted((f, d.name[:2]) for d in dirs for f in d.rglob("*.py"))
    bad = []
    for f, stage in files:
        for line, why in check_file(f, stage):
            bad.append(f"{f.relative_to(root.parent) if root.parent in f.parents else f}:{line}: {why}")
    print(f"검사한 폴더 {[d.name for d in dirs] or '없음'} | 파일 {len(files)}개")
    if bad:
        print("공용 로더(src/loader.py)를 거치지 않는 읽기:")
        print("\n".join("  " + b for b in bad))
        return 1
    print("위반 없음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
