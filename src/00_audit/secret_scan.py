"""00_audit: 커밋 전 저장소 전체 키 검사 (CLAUDE.md 절대 규칙 4).

.env 의 각 키 값(ENV_KEYS)이 다음 어디에도 없는지 확인한다.
  ① 작업 폴더의 모든 파일 (.env, .venv/, .git/ 제외 — git 무시 파일 포함)
  ② git 객체 전체 (git cat-file --batch-all-objects: 커밋·트리·blob, 도달 불가 객체 포함)
  ③ git 인덱스(staging)의 파일 내용
키 값은 출력하지 않고 키 이름과 위치만 보고한다. 하나라도 걸리면 종료 코드 1.

실행: python -m src.00_audit.secret_scan
"""
from __future__ import annotations

import os
import subprocess
import sys
from urllib.parse import quote

from src.common import ENV_KEYS, ROOT, load_env

SKIP_DIRS = (".venv/", ".git/")


def needles() -> dict[str, list[bytes]]:
    load_env()
    out = {}
    for k in ENV_KEYS:
        v = os.environ.get(k, "").strip()
        if v:
            out[k] = sorted({v.encode(), quote(v, safe="").encode()})
    return out


def hits(data: bytes, nd: dict[str, list[bytes]]) -> list[str]:
    return [k for k, vs in nd.items() if any(v in data for v in vs)]


def main() -> int:
    nd = needles()
    found = []
    n_files = 0
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_file() or rel == ".env" or rel.startswith(SKIP_DIRS):
            continue
        n_files += 1
        h = hits(p.read_bytes(), nd)
        if h:
            found.append(("작업 폴더", rel, h))

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True)
    objs = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname)", "--unordered").stdout.split()
    if objs:
        batch = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input=b"\n".join(objs) + b"\n",
                               capture_output=True).stdout
        # --batch 출력: "<oid> <type> <size>\n<content>\n" 반복
        i = 0
        while i < len(batch):
            nl = batch.index(b"\n", i)
            oid, typ, size = batch[i:nl].split()
            body = batch[nl + 1: nl + 1 + int(size)]
            h = hits(body, nd)
            if h:
                found.append(("git 객체", f"{oid.decode()[:10]} ({typ.decode()})", h))
            i = nl + 1 + int(size) + 1
    staged = git("diff", "--cached").stdout
    if hits(staged, nd):
        found.append(("git 인덱스", "staged diff", hits(staged, nd)))

    print(f"검사한 키 {list(nd)} | 작업 폴더 파일 {n_files}개 | git 객체 {len(objs)}개")
    if found:
        for where, what, h in found:
            print(f"  키 발견: [{where}] {what} → {h}")
        return 1
    print("키 값 없음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
