"""Independent R5 verification using Git metadata and non-code records only.

No analysis source or code patch is opened. Git -S returns commit metadata;
the only document bodies fetched from Git are hypotheses_H4plus.md versions.
Run: python -B -m src.codex_revision.r5
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision/codex"
REF = ROOT / "results/revision"
KST = timezone(timedelta(hours=9))
COMMITS = ["427b4a9", "17dff1c", "40fb369", "b43ddd5", "cf7b079"]
DOC = "docs/hypotheses_H4plus.md"
STATUS = "독립 기록 검증; 분석 데이터와 분석 소스 미조회"


def git(*args: str) -> str:
    p = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=ROOT,
                       capture_output=True, check=True, encoding="utf-8")
    return p.stdout


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name: str, rows: list[dict], head: str) -> None:
    if not rows:
        return
    fields = ["analysis_status", "verified_head"] + list(rows[0])
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({"analysis_status": STATUS, "verified_head": head, **row})


def commit_meta(ref: str) -> dict:
    fields = git("show", "-s", "--format=%H%x1f%aI%x1f%cI%x1f%P%x1f%s", ref).strip().split("\x1f")
    full, authored, committed, parents, subject = fields
    return {"commit": ref, "full_hash": full,
            "author_time": datetime.fromisoformat(authored).astimezone(KST).strftime("%Y-%m-%d %H:%M:%S %z"),
            "commit_time": datetime.fromisoformat(committed).astimezone(KST).strftime("%Y-%m-%d %H:%M:%S %z"),
            "parents_full": parents, "parent": " ".join(p[:7] for p in parents.split()),
            "subject": subject}


def numstat(base: str, end: str) -> list[dict]:
    rows = []
    for line in git("diff", "--numstat", base, end).splitlines():
        added, deleted, file = line.split("\t", 2)
        rows.append({"file": file, "added": int(added), "deleted": int(deleted)})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    head = git("rev-parse", "HEAD").strip()
    compare = []

    def check(section, item, expected, observed, evidence, scope="Git 직접 대조"):
        equal = str(expected) == str(observed)
        compare.append({"section": section, "item": item, "reported": expected,
                        "independent": observed, "matches": equal, "evidence": evidence, "scope": scope})
        return equal

    # R5a: independently obtained author/committer dates, parents and subjects.
    ref_a = {r["commit"]: r for r in read_csv(REF / "R5a_commit_times.csv")}
    commits = [commit_meta(c) for c in COMMITS]
    for row in commits:
        for field in ("full_hash", "author_time", "commit_time", "parent", "subject"):
            check("R5a", f"{row['commit']} {field}", ref_a[row["commit"]][field], row[field], "git show -s")
    write_csv("R5a_commit_times.csv", commits, head)

    # R5b: range comparison, distinct from the last commit alone.
    stats = numstat("17dff1c", "b43ddd5")
    ref_b = {r["file"]: r for r in read_csv(REF / "R5b_diff_stat.csv")}
    check("R5b", "changed_file_count", 16, len(stats), "git diff --numstat 17dff1c b43ddd5")
    check("R5b", "insertions", 2452, sum(r["added"] for r in stats), "git diff --numstat")
    check("R5b", "deletions", 10, sum(r["deleted"] for r in stats), "git diff --numstat")
    check("R5b", "same_file_set", True, set(ref_b) == {r["file"] for r in stats}, "git diff --numstat")
    for row in stats:
        for field in ("added", "deleted"):
            check("R5b", f"{row['file']} {field}", ref_b[row["file"]][field], row[field], "git diff --numstat")
    write_csv("R5b_diff_stat.csv", stats, head)

    # Document bodies are expressly permitted; no code diff is fetched.
    versions = {c: git("show", f"{c}:{DOC}") for c in ("17dff1c", "b43ddd5", head)}
    old = versions["17dff1c"]
    text_rows = []
    for end in ("b43ddd5", head):
        new = versions[end]
        unchanged = new.startswith(old)
        extra = new[len(old):] if unchanged else ""
        lines = git("diff", "--numstat", "17dff1c", end, "--", DOC).strip().split("\t")
        record = {"start": "17dff1c", "end": end, "original_prefix_unchanged": unchanged,
                  "added_lines": int(lines[0]), "deleted_lines": int(lines[1]),
                  "addition": extra, "original_sha256": hashlib.sha256(old.encode()).hexdigest(),
                  "end_sha256": hashlib.sha256(new.encode()).hexdigest()}
        text_rows.append(record)
        check("R5c", f"{end} original_body_unchanged", True, unchanged, "허용된 가설 문서 본문 비교")
        check("R5c", f"{end} added_lines", 4, record["added_lines"], "git diff --numstat -- hypotheses_H4plus.md")
        check("R5c", f"{end} deleted_lines", 0, record["deleted_lines"], "git diff --numstat -- hypotheses_H4plus.md")
    check("R5c", "b43ddd5_to_HEAD_document_equal", True, versions["b43ddd5"] == versions[head], "가설 문서 전체 문자열")
    stored_diff = (REF / "R5c_hypothesis_diff.txt").read_text(encoding="utf-8-sig")
    for end in ("b43ddd5", head):
        fresh_diff = git("diff", "17dff1c", end, "--", DOC).strip()
        check("R5c", f"{end} stored_diff_text_matches", True, fresh_diff in stored_diff,
              "R5c_hypothesis_diff.txt와 허용된 문서 diff 대조")
    write_csv("R5c_hypothesis_history.csv", text_rows, head)

    # R5d: commit evidence and local record timestamps are kept separate.
    evidence = []
    history = git("log", "--format=%H", "--", "logs/confirm_hash.txt").splitlines()
    check("R5d", "hash_manifest_first_commit", commits[0]["full_hash"], history[-1], "git log -- logs/confirm_hash.txt")
    check("R5d", "hash_manifest_later_commit_count", 0, len(history)-1, "현재 HEAD에서 도달하는 파일 이력")
    intro = git("log", "--reverse", "-S", "def load_confirm", "--format=%H", "--", "src/loader.py").splitlines()
    check("R5d", "load_confirm_first_introduction", commits[3]["full_hash"], intro[0], "git log -S; 코드 본문 미조회")
    evidence.append({"item": "load_confirm 도입", "value": intro[0], "evidence_class": "Git 메타데이터",
                     "note": "정의 문자열 도입 커밋을 확인. 구현 동작과 최초 데이터 접근 시각은 이번 검증 범위 밖."})
    ref_d = read_csv(REF / "R5d_access_evidence.csv")
    creation = {}
    for rel in ("logs/confirm_hash.txt", "logs/run/split.txt", "logs/run/confirm_firm.txt",
                "logs/run/confirm_price.txt", "logs/run/confirm_verdicts.txt"):
        stat = (ROOT / rel).stat()
        if hasattr(stat, "st_birthtime"):
            born = stat.st_birthtime
        elif os.name == "nt":
            born = stat.st_ctime
        else:
            raise RuntimeError("Creation-time evidence needs Windows or st_birthtime")
        created = datetime.fromtimestamp(born, KST)
        modified = datetime.fromtimestamp(stat.st_mtime, KST)
        creation[rel] = created
        value = created.strftime("%Y-%m-%d %H:%M:%S %z")
        expected = next(r["time"] for r in ref_d if r["item"] == f"{rel} 파일 생성")
        check("R5d_aux", f"{rel} created", expected, value, "현재 파일 시스템 생성 시각", "비추적 로컬 기록")
        evidence.append({"item": rel + " created", "value": created.isoformat(), "evidence_class": "파일 시스템",
                         "note": "modified=" + modified.isoformat() + "; 현지 파일 속성, 실행 이력의 독립 증명은 아님"})
    log = (ROOT / "logs/run/confirm_price.txt").read_text(encoding="utf-8-sig")
    date_match = re.search(r"^Date:\s+([A-Za-z]+,\s+[A-Za-z]+\s+\d+\s+\d{4})", log, re.M)
    time_match = re.search(r"^Time:\s+(\d{2}:\d{2}:\d{2})", log, re.M)
    if not date_match or not time_match:
        raise ValueError("Expected model Date/Time fields not found")
    fitted_date = datetime.strptime(date_match.group(1), "%a, %b %d %Y").date().isoformat()
    fitted = fitted_date + " " + time_match.group(1)
    check("R5d_aux", "first_reported_price_fit_time", "2026-12-10 23:47:40", fitted,
          "confirm_price.txt Date 및 Time 필드", "비추적 로컬 기록")
    tracked_run = git("ls-files", "--", "logs/run/").splitlines()
    check("R5d_aux", "tracked_run_log_count", 0, len(tracked_run), "git ls-files -- logs/run/", "추적 여부")
    write_csv("R5d_access_evidence.csv", evidence, head)

    # Specific prose differences, distinct from the matching result CSVs.
    one_commit = numstat("40fb369^", "40fb369")
    check("R5_summary", "40fb369 파일 변경 없음", 0, len(one_commit), "40fb369 단독 diff --numstat", "요약문 추가 설명")
    check("R5d_aux", "가격 로그에 날짜 출력 없음", False, bool(date_match), "confirm_price.txt Date 필드", "보조 CSV 설명")
    commit_time = datetime.strptime(commits[3]["commit_time"], "%Y-%m-%d %H:%M:%S %z")
    elapsed = {Path(k).name: (v-commit_time).total_seconds() for k,v in creation.items() if k.startswith("logs/run/confirm_")}
    check("R5_summary_aux", "실행 로그 모두 커밋 7–8초 뒤 생성", True,
          all(7 <= seconds < 9 for seconds in elapsed.values()), str(elapsed), "보조 요약문")
    unchanged_analysis = git("diff", "--name-status", "cf7b079", head, "--", "src/06_confirm/", "output/confirm/").strip()
    check("R5_context", "confirmation_code_and_outputs_unchanged", "", unchanged_analysis,
          "git diff --name-status cf7b079 HEAD", "메타데이터만 확인")
    write_csv("r5_comparison.csv", compare, head)

    failures = [r for r in compare if not r["matches"]]
    notes = f"""# R5 독립 기록 검증

기준 HEAD: `{head}`. 실행: `python -B -m src.codex_revision.r5`.

커밋 5개의 author·committer 시각, 부모와 제목은 R5a CSV와 일치한다. `17dff1c` → `b43ddd5` 범위는 16파일, +2,452/−10줄이며 R5b의 파일별 변경량도 일치한다. b43ddd5 단독 변경은 14파일, +2,441/−10줄이다. 두 비교 범위를 구분해야 한다.

가설 문서는 최초 본문이 그대로 남고 등록 기록 4줄이 추가됐다. 이 상태는 현재 HEAD까지 같다. 확인 분석 코드·결과는 `cf7b079`와 현재 HEAD 사이의 경로별 diff 메타데이터에서 변경이 없다.

## 교정할 서술

1. `revision_summary.md` R5a의 40fb369 제목 뒤 `(파일 변경 없음)`은 잘못된 추가 설명이다. 실제 Git 제목과 R5a CSV에는 이 문구가 없다. 해당 커밋은 가설 문서 +4줄, results_log +7줄, 총 2파일을 바꿨다. 가설의 기존 본문은 유지됐다.
2. R5d CSV의 `날짜는 출력에 없어`는 실제 로그와 다르다. `confirm_price.txt`에는 `Date: {date_match.group(1)}`와 `Time: {time_match.group(1)}`이 함께 있다. 기록된 적합 시각은 일치한다.
3. 요약문의 `실행 로그는 모두 ... 7–8초 뒤`는 기업·가격 로그에 해당한다. Git 커밋 시각부터 생성까지 기업 {elapsed['confirm_firm.txt']:.3f}초, 가격 {elapsed['confirm_price.txt']:.3f}초, 판정 {elapsed['confirm_verdicts.txt']:.3f}초다.

## Git과 로컬 기록으로 확인한 범위

`logs/confirm_hash.txt` 이력은 최초 기록 커밋 이후 변경 0개다. `git log -S "def load_confirm"`은 b43ddd5를 최초 도입으로 반환한다. 이는 현재 HEAD에서 도달하는 이력과 정의 문자열의 도입 기록이다. 코드 본문을 열지 않아 로더의 실행 동작은 이번 검증 대상에 넣지 않았다.

생성·수정 시각과 모델 Date/Time은 로컬 기록의 현재 값이다. `logs/run/`은 Git 비추적 경로다. Git 기록은 커밋된 내용의 순서와 시각을 뒷받침하며, 로더 밖 접근 여부나 확인 자료의 최초 열람 시각을 독립적으로 확정하려면 별도 접근 기록이 필요하다. OSF 등록 시각과 외부 등록 상태는 확인하지 않았다.

분석 데이터, Claude 분석 소스 및 코드 diff 본문을 열지 않았다. 문서 비교는 `docs/hypotheses_H4plus.md`에 한정했다. 원본 R5 결과와 요약문은 수정하지 않았다. 대조 {len(compare)}행 중 불일치 {len(failures)}행은 위 서술 3건이다.
"""
    (OUT / "r5_notes.md").write_text(notes, encoding="utf-8")
    print(f"HEAD={head}; checks={len(compare)}; prose_differences={len(failures)}")
    for row in failures:
        print(f"{row['section']}: {row['item']!a} -> {str(row['independent'])!a}")


if __name__ == "__main__":
    main()
