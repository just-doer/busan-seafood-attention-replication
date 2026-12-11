"""06_confirm-0: H3 신뢰 신호 — 정부 수산물 방사능 검사 결과 발표일 목록 (inputs/trust_signals.csv).

연구자 결정 (2026-12-10, logs/open_issues.md #22):
  - 주 지표: 정례 브리핑 '후쿠시마 원전 오염수 방류 관련 일일브리핑' → '후쿠시마 오염수 방류 대응 브리핑'(주 1회).
    해양수산부 보도자료 게시판에서 모은다. 게시판에 없는 회차는 정책브리핑(korea.kr) 보도자료에서 찾고,
    거기도 없으면 status=missing 으로 남긴다 (날짜를 지어내지 않는다).
  - 날짜: 해수부 첨부 파일명 앞 6자리(YYMMDD)로 복원한다. 이상한 것(아래)은 본문 'M월 D일 기준' 날짜로 확인하고
    date_source·date_note 열에 근거를 적는다.
      이상 판정: 파일명 날짜가 없음 / 첨부끼리 다름 / 게시일보다 늦음 / 게시일보다 45일 넘게 이름 /
                회차 순서와 어긋남(앞 회차보다 이르거나 뒤 회차보다 늦음).
  - 해역 조사 결과 보도자료 3건(config trust_signals.adhoc_releases)은 adhoc_release=Y 로 따로 둔다 (보조 분석용).
  - contains_seafood_test (Y/N): 브리핑 본문(게시판 상세 페이지 본문, hwpx 첨부 본문)에 수산물 방사능 검사 결과
    문장이 있는지. 규칙은 SEAFOOD_TEST_RULE.

원자료: data/raw/mof_press/{list,doc,files}/, data/raw/korea_kr/{list,view}/ — 한 번 받은 파일은 다시 받지 않고
덮어쓰지 않는다 (규칙 2). 다시 돌리면 저장된 원자료로 같은 결과를 만든다. 요청 사이 간격: config request_delay_sec.
요청 기록: logs/api_calls.jsonl.

실행: python -m src.06_confirm.trust_signals            (원자료가 없으면 받는다)
      python -m src.06_confirm.trust_signals --offline  (받지 않고 저장된 원자료만 쓴다; 없으면 멈춤)
"""
from __future__ import annotations

import argparse
import html as htmlmod
import re
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from src.common import ROOT, load_config, log_api_call

CFG = load_config()
T = CFG["trust_signals"]
P0, P1 = T["period"]
RAW_MOF = ROOT / CFG["paths"]["raw"] / "mof_press"
RAW_KR = ROOT / CFG["paths"]["raw"] / "korea_kr"
OUT = ROOT / "inputs" / "trust_signals.csv"
MOF = "https://www.mof.go.kr"
KR = "https://www.korea.kr"
UA = {"User-Agent": "Mozilla/5.0 (research data collection)"}

SEAFOOD_TEST_RULE = (
    "브리핑 본문(게시판 본문 또는 hwpx 첨부)의 한 문단(줄) 안에 '수산물', '검사', 'N건' 숫자, 결과어"
    "('적합'·'부적합'·'검출'·'불검출'·'이상') 중 하나가 모두 있으면 Y. 문단 안 여러 문장에 걸쳐도 된다"
    " (예: '…검사 결과는 총 41건이었습니다. 전부 적합입니다.'). 일본산 수입 수산물 검사 결과 문단도 Y."
)
_SEAFOOD = re.compile(r"수산물")
_TEST = re.compile(r"검사")
_COUNT = re.compile(r"\d[\d,]*\s*건")
_RESULT = re.compile(r"적합|검출|이상")

_SESSION: requests.Session | None = None
OFFLINE = False


# ---------------------------------------------------------------- 받기 (원자료 캐시, 덮어쓰지 않음)

def _get(url: str, params: dict | None, dest: Path, source: str) -> bytes:
    global _SESSION
    if dest.exists():
        return dest.read_bytes()
    if OFFLINE:
        raise FileNotFoundError(f"--offline: 원자료 없음 {dest.relative_to(ROOT)}")
    if _SESSION is None:
        _SESSION = requests.Session()
        _SESSION.headers.update(UA)
    time.sleep(T["request_delay_sec"])
    r = _SESSION.get(url, params=params, timeout=90)
    log_api_call(source, r.url, r.status_code, bytes=len(r.content), saved=str(dest.relative_to(ROOT)))
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return r.content


def _text(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")


def _strip(s: str) -> str:
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</tr>|</h\d>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = htmlmod.unescape(s).replace("\xa0", " ")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


# ---------------------------------------------------------------- 해수부 게시판

def mof_list() -> pd.DataFrame:
    b = T["mof_board"]
    rows, page, total = [], 1, None
    while True:
        params = {"menuSeq": b["menuSeq"], "bbsSeq": b["bbsSeq"], "searchSelect": "title", "searchValue": b["title_query"],
                  "searchStartDate": P0, "searchEndDate": P1, "paginationInfo.currentPageNo": page,
                  "recordCountPerPage": 100}
        t = _text(_get(f"{MOF}/doc/ko/selectDocList.do", params, RAW_MOF / "list" / f"title_{b['title_query']}_p{page:02d}.html",
                       "mof_press_list"))
        total = int(re.search(r"총\s*<span>(\d+)</span>", t).group(1))
        got = re.findall(r"fn_selectDoc\('(\d+)'\)\" title=\"\[게시글 바로가기\] ([^\"]*)\"", t)
        rows += [{"docSeq": d, "list_title": htmlmod.unescape(x).strip()} for d, x in got]
        if not got or len({r["docSeq"] for r in rows}) >= total or page > 50:
            break
        page += 1
    df = pd.DataFrame(rows).drop_duplicates("docSeq")
    assert len(df) == total, f"게시판 목록 {len(df)}건 ≠ 총 {total}건"
    return df


def mof_doc(doc_seq: str) -> dict:
    b = T["mof_board"]
    t = _text(_get(f"{MOF}/doc/ko/selectDoc.do", {"docSeq": doc_seq, "menuSeq": b["menuSeq"], "bbsSeq": b["bbsSeq"]},
                   RAW_MOF / "doc" / f"{doc_seq}.html", "mof_press_doc"))
    head = t[t.find('class="bod-detail-header"'):t.find('class="bod-detail-view"')]
    title = _strip(re.search(r"<h\d[^>]*>(.*?)</h\d>", head, re.S).group(1)) if re.search(r"<h\d[^>]*>(.*?)</h\d>", head, re.S) else ""
    m = re.search(r"등록일</p></div>\s*<div class=\"txt-cell\"><p>([\d.]+)</p>", head)
    board_date = pd.Timestamp(m.group(1).strip(".").replace(".", "-")).date()
    files = [(int(n), _strip(name)) for n, name in
             re.findall(r"readDownloadFile\.do\?fileType=MOF_ARTICLE&amp;fileTypeSeq=\d+&amp;fileNum=(\d+)\"[^>]*>"
                        r"(?:<span class=\"blind\">[^<]*</span>)?(.*?)</a>", head, re.S)]
    v0 = t.find('class="bod-detail-view"')
    v1 = t.find('class="bod-post-list"', v0)
    body = _strip(t[v0:v1]) if v0 > 0 else ""
    return {"docSeq": doc_seq, "title": title, "board_date": board_date, "files": files, "body": body,
            "link": f"{MOF}/doc/ko/selectDoc.do?docSeq={doc_seq}&menuSeq={b['menuSeq']}&bbsSeq={b['bbsSeq']}"}


def mof_attachment(doc_seq: str, files: list[tuple[int, str]]) -> tuple[str, str, str]:
    """hwpx가 있으면 hwpx, 없으면 첫 첨부를 받는다. 반환: (받은 파일명, 형식, hwpx 본문 또는 '')."""
    if not files:
        return "", "", ""
    order = sorted(files, key=lambda nf: (not nf[1].lower().endswith(".hwpx"), nf[0]))
    for n, name in order:  # 서버에 없는 첨부(404)는 건너뛰고 다음 첨부를 받는다
        ext = name.rsplit(".", 1)[-1].lower()
        dest = RAW_MOF / "files" / doc_seq / f"{n}.{ext}"
        miss = dest.with_name(dest.name + ".http404")  # 서버에 없는 첨부 표시 (다시 돌릴 때·--offline 에서 같은 길로)
        if miss.exists():
            print(f"   첨부 없음(이전 404) {doc_seq} #{n} '{name}' → 다음 첨부")
            continue
        try:
            raw = _get(f"{MOF}/jfile/readDownloadFile.do", {"fileType": "MOF_ARTICLE", "fileTypeSeq": doc_seq, "fileNum": n},
                       dest, "mof_press_file")
        except requests.HTTPError as e:
            print(f"   첨부 받기 실패 {doc_seq} #{n} '{name}': {e.response.status_code} → 다음 첨부")
            if e.response.status_code == 404:
                miss.parent.mkdir(parents=True, exist_ok=True)
                miss.write_text(f"{e.response.url}\n", encoding="utf-8")
            continue
        assert len(raw) > 0
        return name, ext, hwpx_text(dest) if ext == "hwpx" else ""
    return "", "다운로드 실패", ""


def hwpx_text(f: Path) -> str:
    """hwpx(zip) 본문 section XML의 글자만 (문단마다 줄바꿈). pdf·hwp는 읽지 않는다 (파서 없음)."""
    with zipfile.ZipFile(f) as z:
        secs = sorted(n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n))
        parts = []
        for n in secs:
            x = z.read(n).decode("utf-8", errors="replace")
            x = re.sub(r"</hp:p>", "\n", x)
            parts.append(htmlmod.unescape(re.sub(r"<[^>]+>", "", x)))
    return re.sub(r"\n\s*\n+", "\n", "\n".join(parts))


# ---------------------------------------------------------------- 정책브리핑 (korea.kr)

def kr_list() -> pd.DataFrame:
    rows, page = [], 1
    while page <= 60:
        params = {"srchWord": T["korea_kr_query"], "startDate": P0, "endDate": P1, "period": "direct", "pageIndex": page}
        t = _text(_get(f"{KR}/briefing/pressReleaseList.do", params, RAW_KR / "list" / f"p{page:02d}.html", "korea_kr_list"))
        items = re.findall(r'pressReleaseView\.do\?newsId=(\d+)[^"]*">(.*?)</a>', t, re.S)
        if not items:
            break
        for nid, blk in items:
            s = _strip(blk).replace("\n", " ")
            m = re.search(r"(\d{4}-\d{2}-\d{2})\s+(\S+)\s*$", s)
            rows.append({"newsId": nid, "kr_text": s, "kr_date": m.group(1) if m else None, "kr_agency": m.group(2) if m else None})
        page += 1
    return pd.DataFrame(rows).drop_duplicates("newsId")


def kr_view(news_id: str) -> dict:
    t = _text(_get(f"{KR}/briefing/pressReleaseView.do", {"newsId": news_id}, RAW_KR / "view" / f"{news_id}.html", "korea_kr_view"))
    title = _strip(re.search(r'id="titleText" name="titleText" value="([^"]*)"', t).group(1))
    pub = re.search(r'"datePublished":\s*"(\d{4}-\d{2}-\d{2})', t).group(1)
    b0 = t.find('class="view_cont"')
    b1 = t.find('class="filedown"', b0) if t.find('class="filedown"', b0) > 0 else t.find("<!--// E: file Down", b0)
    b1 = b1 if b1 > 0 else b0 + 200000
    body = _strip(t[b0:t.find('class="filedown"', b0)]) if t.find('class="filedown"', b0) > 0 else _strip(t[b0:b1])
    body = body.split("이 자료는 텍스트에 한하여")[0]  # 저작권 안내 뒤(사이트 공통 영역)는 버린다
    f0 = t.find('class="filedown"')
    fblk = t[f0:t.find("</dl>", f0)] if f0 > 0 else ""
    files = [(fid, _strip(name)) for fid, name in
             re.findall(r'<span><a href="/common/download\.do\?fileId=(\d+)&amp;tblKey=GMN">\s*<img[^>]*>(.*?)</a>', fblk, re.S)]
    att_name, att_ext, att_text = "", "", ""
    if files:
        fid, att_name = next(((i, n) for i, n in files if n.lower().endswith(".hwpx")), files[0])
        att_ext = att_name.rsplit(".", 1)[-1].lower()
        dest = RAW_KR / "files" / news_id / f"{fid}.{att_ext}"
        _get(f"{KR}/common/download.do", {"fileId": fid, "tblKey": "GMN"}, dest, "korea_kr_file")
        att_text = hwpx_text(dest) if att_ext == "hwpx" else ""
    return {"newsId": news_id, "title": title, "kr_pub_date": pd.Timestamp(pub).date(), "body": body,
            "files": files, "attach_name": att_name, "attach_ext": att_ext, "attach_text": att_text,
            "link": f"{KR}/briefing/pressReleaseView.do?newsId={news_id}"}


# ---------------------------------------------------------------- 판정

def briefing_no(title: str) -> int | None:
    m = re.search(r"\((\d+)\s*(?:일)?\s*차", title)
    return int(m.group(1)) if m else None


def is_briefing_title(title: str) -> bool:
    return bool(re.search(r"오염수", title) and re.search(r"브리핑", title) and briefing_no(title) is not None)


def seafood_test_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        if _SEAFOOD.search(line) and _TEST.search(line) and _COUNT.search(line) and _RESULT.search(line):
            out.append(line.strip())
    return out


def file_prefix_date(name: str) -> date | None:
    m = re.match(r"\s*(\d{2})(\d{2})(\d{2})[_\s(]", name)  # 'YYMMDD_…' 또는 'YYMMDD(조간)…'·'YYMMDD(즉시)…'
    if not m:
        return None
    try:
        return date(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def body_dates(text: str) -> list[tuple[int, int]]:
    """본문의 'M월 D일 기준' / '(M.D.) 기준' 날짜들 (연도 없음)."""
    out = [(int(a), int(b)) for a, b in re.findall(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일\s*기준", text)]
    out += [(int(a), int(b)) for a, b in re.findall(r"\(\s*(\d{1,2})\.\s*(\d{1,2})\.?\s*\)\s*기준", text)]
    return out


def resolve_body_date(md: list[tuple[int, int]], anchor: date) -> date | None:
    """연도 없는 본문 날짜를 anchor(게시일)에서 가장 가까운 날짜로 (anchor 이후 7일까지만 허용)."""
    cands = []
    for m, d in md:
        for y in (anchor.year - 1, anchor.year, anchor.year + 1):
            try:
                c = date(y, m, d)
            except ValueError:
                continue
            if c <= anchor + timedelta(days=7):
                cands.append(c)
    return max(cands) if cands else None


def main() -> None:
    global OFFLINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    OFFLINE = ap.parse_args().offline

    # 1. 해수부 게시판 정례 브리핑
    lst = mof_list()
    br = lst[lst.list_title.map(is_briefing_title)].copy()
    skipped = lst[~lst.list_title.map(is_briefing_title)]
    print(f"[해수부] 제목 '{T['mof_board']['title_query']}' 검색 {len(lst)}건 → 회차 있는 오염수 브리핑 {len(br)}건, 제외 {len(skipped)}건")
    for _, r in skipped.iterrows():
        print(f"   제외: {r.docSeq} {r.list_title}")
    recs = []
    for i, d in enumerate(br.docSeq):
        doc = mof_doc(d)
        fname, ext, hwpx_txt = mof_attachment(d, doc["files"])
        prefixes = {file_prefix_date(f) for _, f in doc["files"]} - {None}
        recs.append({**doc, "briefing_no": briefing_no(doc["title"] or br.list_title.iloc[i]),
                     "file_dates": sorted(prefixes), "attach_name": fname, "attach_ext": ext, "attach_text": hwpx_txt,
                     "source": "mof_board"})
        if (i + 1) % 50 == 0:
            print(f"   상세·첨부 {i + 1}/{len(br)}")
    mof = pd.DataFrame(recs)
    dup = mof.briefing_no.duplicated(keep=False)
    assert not dup.any(), f"해수부 게시판 같은 회차 중복: {mof[dup][['docSeq', 'title']].values.tolist()}"

    # 2. 날짜 복원
    mof = mof.sort_values("briefing_no").reset_index(drop=True)
    mof["file_date"] = [fd[0] if len(fd) == 1 else None for fd in mof.file_dates]
    reasons = []
    for i, r in mof.iterrows():
        why = []
        if len(r.file_dates) == 0:
            why.append("파일명 날짜 없음")
        elif len(r.file_dates) > 1:
            why.append(f"첨부 파일명 날짜가 서로 다름 {[str(x) for x in r.file_dates]}")
        else:
            fd = r.file_date
            if fd > r.board_date:
                why.append(f"파일명 날짜 {fd}가 게시일 {r.board_date}보다 늦음")
            if (r.board_date - fd).days > 45:
                why.append(f"파일명 날짜 {fd}가 게시일 {r.board_date}보다 {(r.board_date - fd).days}일 이름")
            prv = mof.file_date.iloc[i - 1] if i > 0 else None
            nxt = mof.file_date.iloc[i + 1] if i + 1 < len(mof) else None
            if prv is not None and fd < prv:
                why.append(f"앞 회차({mof.briefing_no.iloc[i - 1]}차, {prv})보다 이름")
            if nxt is not None and fd > nxt:
                why.append(f"뒤 회차({mof.briefing_no.iloc[i + 1]}차, {nxt})보다 늦음")
        reasons.append("; ".join(why))
    mof["anomaly"] = reasons
    dates, src, note = [], [], []
    for _, r in mof.iterrows():
        if not r.anomaly:
            dates.append(r.file_date)
            src.append("file_prefix")
            note.append(f"첨부 '{r.attach_name or r.files[0][1]}' 앞 6자리; 게시일 {r.board_date}")
            continue
        md = body_dates(r.body) or body_dates(r.attach_text)
        bd = resolve_body_date(md, r.board_date)
        if bd is None:
            dates.append(None)
            src.append("unresolved")
            note.append(f"이상: {r.anomaly}; 본문 '기준' 날짜 없음")
        else:
            dates.append(bd)
            src.append("body_date")
            note.append(f"이상: {r.anomaly}; 본문 '{md[0][0]}월 {md[0][1]}일 기준' → {bd} (게시일 {r.board_date} 기준 연도)")
    mof["date"], mof["date_source"], mof["date_note"] = dates, src, note

    # 3. 빠진 회차 → 정책브리핑
    nmax = int(mof.briefing_no.max())
    missing = sorted(set(range(1, nmax + 1)) - set(mof.briefing_no))
    print(f"[해수부] 회차 {mof.briefing_no.min()}–{nmax}, 게시판에 없는 회차 {len(missing)}개: {missing}")
    kl = kr_list()
    kl["briefing_no"] = kl.kr_text.map(briefing_no)
    kl = kl[kl.kr_text.map(lambda s: bool(re.search(r"오염수", s) and re.search(r"브리핑", s)))]
    order = {a: i for i, a in enumerate(T["korea_kr_agency_order"])}
    krr = []
    for n in missing:
        c = kl[kl.briefing_no == n].copy()
        if c.empty:
            krr.append({"briefing_no": n, "source": "missing", "date_source": "missing",
                        "date_note": "해수부 게시판·정책브리핑 모두 없음", "title": "", "link": ""})
            continue
        c["rank"] = c.kr_agency.map(lambda a: order.get(a, 99))
        c = c.sort_values(["rank", "newsId"])
        v = kr_view(c.newsId.iloc[0])
        alts = ", ".join(f"{a}:{nid}" for a, nid in zip(c.kr_agency.iloc[1:], c.newsId.iloc[1:]))
        md = body_dates(v["body"]) or body_dates(v["attach_text"])
        bd = resolve_body_date(md, v["kr_pub_date"])
        fds = {file_prefix_date(f) for _, f in v["files"]} - {None}
        fd = next(iter(fds)) if len(fds) == 1 else None
        if fd is not None and fd <= v["kr_pub_date"] and (v["kr_pub_date"] - fd).days <= 45:
            d_, s_ = fd, "file_prefix"
            why = f"첨부 '{v['attach_name']}' 앞 6자리"
        elif bd is not None:
            d_, s_ = bd, "body_date"
            why = f"파일명 날짜 이상({sorted(map(str, fds))}); 본문 '{md[0][0]}월 {md[0][1]}일 기준'"
        else:
            d_, s_ = None, "unresolved"
            why = f"파일명 날짜 이상({sorted(map(str, fds))}), 본문 기준일 없음"
        chk = "본문 기준일 없음" if bd is None else ("본문 기준일 일치" if bd == d_ else f"본문 기준일 {bd}")
        krr.append({"briefing_no": n, "source": f"korea_kr({c.kr_agency.iloc[0]})", "title": v["title"], "link": v["link"],
                    "date": d_, "date_source": s_,
                    "date_note": f"{why}; 정책브리핑 게시일 {v['kr_pub_date']}; {chk}; 같은 회차 다른 기관 {alts or '없음'}",
                    "body": v["body"], "attach_text": v["attach_text"], "attach_name": v["attach_name"],
                    "attach_ext": v["attach_ext"], "board_date": v["kr_pub_date"]})
    kr = pd.DataFrame(krr)

    # 4. 별도 발표 (보조)
    adh = []
    for d in T["adhoc_releases"]:
        doc = mof_doc(d)
        fname, ext, hwpx_txt = mof_attachment(d, doc["files"])
        fd = file_prefix_date(fname) if fname else None
        # 보도 시점 = 파일명 날짜 ('(조간)'은 다음날 아침 보도라 게시일 + 1일까지 허용)
        ok = fd is not None and -1 <= (doc["board_date"] - fd).days <= 45
        emb = re.match(r"\s*\d{6}\(([^)]*)\)", fname or "")
        adh.append({**doc, "briefing_no": None, "attach_name": fname, "attach_ext": ext, "attach_text": hwpx_txt,
                    "source": "mof_board", "date": fd if ok else doc["board_date"],
                    "date_source": "file_prefix" if ok else "board_date",
                    "date_note": f"첨부 '{fname}' 앞 6자리{' (' + emb.group(1) + ')' if emb else ''}; 게시일 {doc['board_date']}"})
    adh = pd.DataFrame(adh)

    # 5. 수산물 방사능 검사 결과 포함 여부
    allr = pd.concat([mof.assign(release_type="regular_briefing"), kr.assign(release_type="regular_briefing"),
                      adh.assign(release_type="adhoc_release")], ignore_index=True)
    allr["body"] = allr.body.fillna("")
    allr["attach_text"] = allr.attach_text.fillna("")
    yb = allr.body.map(lambda s: len(seafood_test_lines(s)) > 0)
    ya = allr.attach_text.map(lambda s: len(seafood_test_lines(s)) > 0)
    has_att = allr.attach_text.str.len() > 0
    has_body = allr.body.str.len() > 200  # 정책브리핑 페이지는 본문이 비어 있고 첨부에만 글이 있다
    allr["contains_seafood_test"] = (yb | ya).map({True: "Y", False: "N"})
    allr.loc[allr.source == "missing", "contains_seafood_test"] = ""
    allr["test_text_source"] = ["missing" if s == "missing" else "+".join([k for k, ok in (("body", b), ("hwpx", h)) if ok])
                                for s, b, h in zip(allr.source, has_body, has_att)]
    allr["body_hwpx_agree"] = ["" if not (b and h) else ("Y" if x == y else "N") for b, h, x, y in zip(has_body, has_att, yb, ya)]
    allr["seafood_test_excerpt"] = [((seafood_test_lines(b) or seafood_test_lines(a)) or [""])[0][:160]
                                    for b, a in zip(allr.body, allr.attach_text)]
    allr["adhoc_release"] = (allr.release_type == "adhoc_release").map({True: "Y", False: "N"})

    # 6. 정례 브리핑 주기 (전 회차와의 날짜 간격)
    reg = allr[(allr.release_type == "regular_briefing") & allr.date.notna()].sort_values("briefing_no")
    gap = pd.to_datetime(reg.date).diff().dt.days
    allr.loc[reg.index, "gap_days_prev"] = gap.values
    allr["date"] = pd.to_datetime(allr.date).dt.date
    allr["board_date"] = pd.to_datetime(allr.board_date).dt.date

    cols = ["date", "title", "link", "release_type", "adhoc_release", "briefing_no", "contains_seafood_test", "source",
            "date_source", "date_note", "board_date", "gap_days_prev", "test_text_source", "body_hwpx_agree",
            "attach_name", "seafood_test_excerpt"]
    out = allr[cols].sort_values(["release_type", "briefing_no", "date"], na_position="last")
    out = pd.concat([out[out.release_type == "regular_briefing"].sort_values("briefing_no"),
                     out[out.release_type == "adhoc_release"].sort_values("date")])
    out["briefing_no"] = out.briefing_no.astype("Int64")
    out["gap_days_prev"] = out.gap_days_prev.astype("Int64")
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    reg = out[out.release_type == "regular_briefing"]
    print(f"[결과] {OUT.relative_to(ROOT)}: 정례 브리핑 {len(reg)}행 (회차 1–{nmax}), 별도 발표 {len(out) - len(reg)}행")
    print("   출처:", reg.source.value_counts().to_dict())
    print("   날짜 근거:", reg.date_source.value_counts().to_dict())
    print("   contains_seafood_test:", reg.contains_seafood_test.value_counts().to_dict())
    print("   본문·hwpx 판정 일치:", reg.body_hwpx_agree.value_counts().to_dict())
    print("   첨부 형식:", allr[allr.release_type == "regular_briefing"].attach_ext.value_counts().to_dict())
    bad = reg[reg.date_source.isin(["unresolved"])]
    if len(bad):
        print("날짜를 확정하지 못한 회차:", bad.briefing_no.tolist())
        sys.exit(1)


if __name__ == "__main__":
    main()
