"""R5. 기록 확인 (사후 탐색 분석 아님: 기록 대조. 데이터를 읽지 않는다).

1) 17dff1c, b43ddd5, cf7b079 (+ 참고 427b4a9 해시 기록, 40fb369 OSF 링크) 커밋 시각.
2) b43ddd5가 17dff1c 대비 바꾼 파일(--stat)과 사전등록 문서(docs/hypotheses_H4plus.md)의 바뀐 줄 원문.
3) 확인 데이터 접근 시점 근거: logs/confirm_hash.txt 기록 커밋, src/loader.py load_confirm 도입 커밋,
   logs/run/confirm_*.txt(깃 추적 안 함) 생성·수정 시각 (파일 시스템 시각), confirm_price.txt 안 모형 적합 시각.
산출: results/revision/R5a_commit_times.csv, R5b_diff_stat.csv, R5c_hypothesis_diff.txt, R5d_access_evidence.csv
실행: python -m src.09_revision.r5_records
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
from datetime import datetime, timezone, timedelta

import pandas as pd

rv = importlib.import_module("src.09_revision.common")
ROOT = rv.ROOT
KST = timezone(timedelta(hours=9))
COMMITS = ["427b4a9", "17dff1c", "40fb369", "b43ddd5", "cf7b079"]


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def ftime(p) -> dict:
    s = os.stat(p)
    birth = getattr(s, "st_birthtime", s.st_ctime)  # Windows: st_ctime = 생성 시각
    f = lambda t: datetime.fromtimestamp(t, KST).strftime("%Y-%m-%d %H:%M:%S %z")
    return {"created": f(birth), "modified": f(s.st_mtime)}


def main() -> None:
    rows = []
    for h in COMMITS:
        full, ai, ci, parent, subj = git("show", "-s", "--format=%H%x1f%ai%x1f%ci%x1f%p%x1f%s", h).strip().split("\x1f")
        rows.append({"commit": h, "full_hash": full, "author_time": ai, "commit_time": ci, "parent": parent, "subject": subj})
    T = pd.DataFrame(rows)
    rv.save(T, "R5a_commit_times")

    stat = []
    for ln in git("diff", "--numstat", "17dff1c", "b43ddd5").splitlines():
        a, d, f = ln.split("\t")
        stat.append({"file": f, "added": a, "deleted": d})
    rv.save(pd.DataFrame(stat), "R5b_diff_stat")

    hyp = git("diff", "17dff1c", "b43ddd5", "--", "docs/hypotheses_H4plus.md")
    body_later = git("diff", "17dff1c", "HEAD", "--", "docs/hypotheses_H4plus.md")
    (rv.OUT / "R5c_hypothesis_diff.txt").write_text(
        "# 17dff1c → b43ddd5, docs/hypotheses_H4plus.md\n" + hyp +
        "\n\n# 17dff1c → HEAD, docs/hypotheses_H4plus.md (참고)\n" + body_later, encoding="utf-8")

    ev = [{"item": "confirm_hash.txt 기록 커밋", "time": git("log", "-1", "--format=%ci", "--", "logs/confirm_hash.txt").strip(),
           "source": "git log -- logs/confirm_hash.txt", "note": "이후 이 파일을 바꾼 커밋 수: " +
           str(len(git("log", "--format=%h", "--", "logs/confirm_hash.txt").split()) - 1)},
          {"item": "load_confirm() 처음 들어간 커밋",
           "time": git("log", "--reverse", "-S", "def load_confirm", "--format=%h %ci", "--", "src/loader.py").splitlines()[0],
           "source": "git log -S 'def load_confirm' -- src/loader.py",
           "note": "그 전에는 load()가 확인 경로를 거부하므로 공용 로더로 확인 표본을 읽을 길이 없다"}]
    for f in ["confirm_hash.txt", "run/split.txt", "run/confirm_firm.txt", "run/confirm_price.txt", "run/confirm_verdicts.txt"]:
        p = ROOT / "logs" / f
        t = ftime(p)
        ev.append({"item": f"logs/{f} 파일 생성", "time": t["created"], "source": "파일 시스템 생성 시각",
                   "note": f"수정 {t['modified']}" + ("; logs/run/은 git 추적 안 함" if f.startswith("run/") else "")})
    log = (ROOT / "logs/run/confirm_price.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Time:\s+(\d\d:\d\d:\d\d)", log)
    dm = re.search(r"Date:\s+(\w{3}, \w{3} \d{1,2} \d{4})", log)
    day = datetime.strptime(dm.group(1), "%a, %b %d %Y").strftime("%Y-%m-%d") if dm else "확인 불가"
    ev.append({"item": "확인 표본 첫 가격 모형 적합 (PanelOLS 출력 Date·Time)",
               "time": f"{day} {m.group(1) if m else '확인 불가'}", "source": "logs/run/confirm_price.txt",
               "note": f"PanelOLS 출력의 Date 필드({dm.group(1) if dm else '확인 불가'})와 Time 필드에서 읽음"})
    ev.append({"item": "해시 검증 시각을 따로 남긴 로그", "time": "확인 불가", "source": "—",
               "note": "load_confirm은 읽기 직전마다 해시를 검사하지만 시각을 기록하지 않는다. 첫 실행 로그 생성 시각이 가장 가까운 근거"})
    E = pd.DataFrame(ev)
    rv.save(E, "R5d_access_evidence")
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(T.to_string(index=False)); print(pd.DataFrame(stat).to_string(index=False)); print(E.to_string(index=False)); print(hyp)


if __name__ == "__main__":
    main()
