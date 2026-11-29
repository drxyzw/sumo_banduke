"""sumo-hositori.com (大相撲星取表) の取得とパース。

ページは Shift_JIS(cp932)。幕内・十両 (と幕下上位が載っていればそれも) について、
行ごとに 位置(番付)・シコ名・部屋・星取(○●□■や等)・対戦相手・成績 を持つ。
出典: https://sumo-hositori.com/ (個人サイト。1ページずつ ≥3秒間隔で取得)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .web import CachedSite

BASE = "https://sumo-hositori.com/"
INDEXES = ["era/S30-39.html", "era/S40-49.html", "era/S50-59.html",
           "era/H0.html", "era/H1.html", "era/H2.html", "era/R0.html"]
_ERA_BASE = {"S": 1925, "H": 1988, "R": 2018}
_PAGE_RE = re.compile(r"([^/]+)/([SHR])(\d+)-(\d+)\.html$")
_FW = str.maketrans("０１２３４５６７８９", "0123456789")
RANK_NAMES = {"横綱": "Yokozuna", "大関": "Ozeki", "関脇": "Sekiwake", "小結": "Komusubi",
              "前頭": "Maegashira", "十両": "Juryo", "幕下": "Makushita"}
DIV_OF = {"Yokozuna": "Makuuchi", "Ozeki": "Makuuchi", "Sekiwake": "Makuuchi", "Komusubi": "Makuuchi",
          "Maegashira": "Makuuchi", "Juryo": "Juryo", "Makushita": "Makushita"}


# 新しい場所が増えるのは現在の元号の索引だけなので、これだけ毎回取り直す (他の索引は無ければ取得)
REFRESH_INDEXES = ["era/R0.html"]


def hositori_targets(index: dict[str, str], final: set[str], first: str, last: str) -> list[str]:
    """取得対象の場所: 索引にあり、first..last の範囲で、かつ state.json で確定済みのもの。

    開催中・未確定の場所のページは (後で更新されるので) 取得もキャッシュもしない。
    """
    return [b for b in sorted(index) if first <= b <= last and b in final]


def page_basho_id(href: str) -> tuple[str, str] | None:
    """'../R0/R7-7.html' -> ('202507', 'R0/R7-7.html')"""
    m = _PAGE_RE.search(href)
    if not m:
        return None
    d, e, y, mo = m.groups()
    return f"{_ERA_BASE[e] + int(y)}{int(mo):02d}", f"{d}/{e}{y}-{mo}.html"


def parse_index(html: str) -> dict[str, str]:
    out = {}
    for href in re.findall(r"href=['\"]?([^'\" >]+)", html):
        r = page_basho_id(href)
        if r:
            out[r[0]] = r[1]
    return out


@dataclass
class Row:
    division: str       # Makuuchi / Juryo / Makushita
    rank_name: str      # Yokozuna ... Makushita
    rank_number: int | None
    ordinal: int        # 同一 (rank_name, side) 内の出現順 (1始まり)
    side: str           # East / West
    shikona_jp: str
    heya_jp: str
    age: int | None
    marks: str          # 15文字: 星取記号 (○●□■や 等)
    opponents: list[str] = field(default_factory=list)
    record: str = ""
    wins: int | None = None
    losses: int | None = None
    absences: int | None = None


def _text(cell: str) -> str:
    s = re.sub(r"<br\s*/?>", "", cell, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("&nbsp;", "").replace("　", "").replace(" ", "")
    return s.strip()


def _to_int(s: str) -> int | None:
    s = s.translate(_FW)
    return int(s) if s.isdigit() else None


def parse_record(s: str) -> tuple[int | None, int | None, int | None]:
    """'１勝４敗１０休' -> (1,4,10)。'全休' -> (0,0,15)。"""
    s = s.translate(_FW)
    s = s.replace("－", "-")
    m = re.fullmatch(r"(\d+)-(\d+)", s)  # 幕下上位は '３－５' 形式
    if m:
        return int(m.group(1)), int(m.group(2)), None
    if "全休" in s:
        return 0, 0, 15
    w = re.search(r"(\d+)勝", s)
    l = re.search(r"(\d+)敗", s)
    a = re.search(r"(\d+)休", s)
    if not (w or l or a):
        return None, None, None
    return (int(w.group(1)) if w else 0, int(l.group(1)) if l else 0, int(a.group(1)) if a else 0)


_CELL = r"<td([^>]*)>((?:(?!<td|</td>|<table|</table>|<tr|</tr>).)*)</td>"
_ROW_RE = re.compile(
    r"<tr>\s*" + _CELL + r"\s*" + _CELL + r"\s*(?:" + _CELL + r"\s*)?"
    r"<td><table border='0'[^>]*>(.*?)</table></td>\s*" + _CELL + r"\s*</tr>", re.S)

_SECTION_RE = re.compile(r"<b>(幕内|十両|幕下上位|幕下|三段目|序二段|序ノ口)</b>")
_TABLE_RE = re.compile(r"<table(?=[^>]*border=[\"']1[\"'])[^>]*>")


def _parse_rank(txt: str) -> tuple[str | None, int | None]:
    """位置表記 -> (rank_name, number)。'張出横綱' なども基本の階級名にそろえる。"""
    t = txt.translate(_FW)
    if t.startswith("張出"):
        t = t[2:]
    for jp, en in RANK_NAMES.items():
        if t.startswith(jp):
            rest = t[len(jp):]
            n = re.search(r"\d+", rest)
            return en, (int(n.group()) if n else (1 if "筆頭" in rest else None))
    return None, None


def parse_basho(html: str) -> list[Row]:
    """幕内・十両・幕下上位の行を返す。

    どの節も東西別の2表。行は 位置/シコ名/(部屋+年齢)/星取/成績。
    部屋の列があるのは幕内だけで、十両・幕下上位は無い (heya_jp は空文字)。
    """
    rows: list[Row] = []
    pieces = _SECTION_RE.split(html)
    for k in range(1, len(pieces), 2):
        title, body = pieces[k], pieces[k + 1]
        if title not in ("幕内", "十両", "幕下上位"):
            continue
        tables = _TABLE_RE.split(body)[1:]
        groups = list(zip(("East", "West"), tables[:2]))
        for side, part in groups:
            counter: dict[str, int] = {}
            for m in _ROW_RE.finditer(part):
                rank_txt, shikona = _text(m.group(2)), _text(m.group(4))
                heya_raw = m.group(6) if m.group(6) is not None else ""
                if not shikona:
                    continue
                if title == "幕内":
                    name, num = _parse_rank(rank_txt)
                elif title == "十両":
                    name, num = _parse_rank(rank_txt) if rank_txt.startswith("十両") else ("Juryo", _to_int(rank_txt))
                else:
                    name, num = "Makushita", _to_int(rank_txt)
                if name is None:
                    continue
                counter[name] = counter.get(name, 0) + 1
                heya = _text(heya_raw)
                age_m = re.search(r"(\d+)$", heya.translate(_FW))
                age = int(age_m.group(1)) if age_m else None
                heya = re.sub(r"[0-9０-９]+$", "", heya).strip()
                trs = re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(7), re.S)
                tds = [_text(x) for _, x in re.findall(_CELL, trs[0], re.S)] if trs else []
                opps = [_text(x) for _, x in re.findall(_CELL, trs[1], re.S)] if len(trs) > 1 else []
                rec = _text(m.group(9))
                w, l, a = parse_record(rec)
                rows.append(Row(DIV_OF[name], name, num, counter[name], side, shikona, heya, age,
                                "".join(tds), opps, rec, w, l, a))
    return rows


class Hositori:
    def __init__(self, raw_dir: Path, min_interval: float = 3.0):
        self.site = CachedSite(BASE, raw_dir / "hositori", min_interval)

    def index(self, refresh: bool = True) -> dict[str, str]:
        out: dict[str, str] = {}
        for rel in INDEXES:
            out.update(parse_index(self.site.get_text(rel, "cp932", refresh=refresh and rel in REFRESH_INDEXES)))
        return out

    def basho(self, rel: str) -> list[Row]:
        return parse_basho(self.site.get_text(rel, "cp932"))
