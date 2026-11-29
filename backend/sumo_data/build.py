"""data/raw (キャッシュ済み生JSON) から SQLite (data/sumo.db) を再構築する。ネットワーク不使用。"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .fetch import DIVISIONS, read_json, _parse_date

SCHEMA = """
CREATE TABLE basho (
    basho_id   TEXT PRIMARY KEY,   -- 'YYYYMM'
    start_date TEXT, end_date TEXT, location TEXT,
    has_data   INTEGER NOT NULL    -- 0: 中止・データなし (例: 201103)
);
CREATE TABLE rikishi (
    rikishi_id INTEGER PRIMARY KEY,
    shikona_en TEXT, shikona_jp TEXT,
    heya       TEXT,               -- 現在の部屋 (場所ごとの履歴ではない)
    birth_date TEXT, shusshin TEXT, height REAL, weight REAL,
    debut      TEXT, intai TEXT,   -- intai: 引退日 (現役は NULL)
    sumodb_id  INTEGER, nsk_id INTEGER,
    in_master  INTEGER NOT NULL    -- 0: /rikishis マスタに無く、番付データからだけ補った行
);
CREATE TABLE banzuke (
    basho_id TEXT NOT NULL, rikishi_id INTEGER NOT NULL,
    division TEXT NOT NULL,
    rank_raw TEXT, rank_value INTEGER,
    rank_name TEXT,                -- 'Yokozuna','Maegashira','Makushita',... (階級名)
    rank_number INTEGER,           -- 枚数 (横綱/大関等で付かない場合は NULL)
    tsukedashi INTEGER NOT NULL,   -- 1: 幕下付出など ('Makushita 60 TD')
    side TEXT,                     -- 'East'/'West'
    banzuke_order INTEGER,         -- 場所内の通し順 (rank_value, 東が先, API の並び順)
    shikona_en_at_basho TEXT,
    wins INTEGER, losses INTEGER, absences INTEGER,
    PRIMARY KEY (basho_id, rikishi_id)
);
CREATE TABLE bout (
    basho_id TEXT NOT NULL, day INTEGER NOT NULL, rikishi_id INTEGER NOT NULL,
    opponent_id INTEGER,           -- 休場(absent)は NULL
    result TEXT NOT NULL,          -- win/loss/absent (API の 'fusen win'/'fusen loss' は win/loss + fusen=1 に正規化)
    fusen INTEGER NOT NULL,        -- 1: 不戦勝/不戦敗 (kimarite は 'fusen')
    kimarite TEXT,
    division TEXT NOT NULL,        -- rikishi_id 側の所属階級
    PRIMARY KEY (basho_id, day, rikishi_id)
);
CREATE INDEX idx_banzuke_rikishi ON banzuke(rikishi_id, basho_id);
CREATE INDEX idx_banzuke_order ON banzuke(basho_id, banzuke_order);
CREATE INDEX idx_bout_rikishi ON bout(rikishi_id, basho_id);
CREATE INDEX idx_bout_opp ON bout(opponent_id, basho_id);
CREATE INDEX idx_bout_basho ON bout(basho_id, day);
"""

_RANK_RE = re.compile(
    r"^\s*(?P<name>.*?)\s*(?P<num>\d+)?\s*(?P<td>TD)?\s*(?P<side>East|West)?\s*$")


def parse_rank(rank: str | None) -> tuple[str | None, int | None, str | None]:
    """'Maegashira 1 East' -> ('Maegashira', 1, 'East')。'Makushita 60 TD' の TD は読み捨てる
    (付出かどうかは is_tsukedashi で判定)。

    枚数・東西が無い表記 ('Yokozuna', 'Haridashi Ozeki' など) は該当部分を None にする。
    """
    if not rank:
        return None, None, None
    m = _RANK_RE.match(rank)
    name = (m.group("name") or "").strip() or None
    num = int(m.group("num")) if m.group("num") else None
    return name, num, m.group("side")


def is_tsukedashi(rank: str | None) -> bool:
    return bool(rank) and re.search(r"\bTD\b", rank) is not None


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def build(raw: Path, db_path: Path, log=print) -> None:
    tmp = db_path.with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)

    # --- rikishi master
    master_path = raw / "rikishis" / "rikishis.json.gz"
    master = read_json(master_path) if master_path.exists() else []
    for r in master:
        con.execute(
            "INSERT OR REPLACE INTO rikishi VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1)",
            (r["id"], r.get("shikonaEn"), r.get("shikonaJp"), r.get("heya") or None,
             (r.get("birthDate") or "")[:10] or None, r.get("shusshin") or None,
             _num(r.get("height")) or None, _num(r.get("weight")) or None,
             r.get("debut") or None, (r.get("intai") or "")[:10] or None,
             r.get("sumodbId"), r.get("nskId")))
    known = {r["id"] for r in master}

    # --- basho / banzuke / bout
    extra: dict[int, str] = {}  # マスタに無い力士: id -> shikona
    n_basho = 0
    for meta_path in sorted((raw / "basho").glob("*.json.gz")):
        bid = meta_path.name.split(".")[0]
        meta = read_json(meta_path)
        start, end = _parse_date(meta.get("startDate")), _parse_date(meta.get("endDate"))
        banzuke_dir = raw / "banzuke" / bid
        has_data = int(end is not None and banzuke_dir.exists())
        con.execute("INSERT INTO basho VALUES (?,?,?,?,?)",
                    (bid, start and start.isoformat(), end and end.isoformat(),
                     meta.get("location") or None, has_data))
        if not has_data:
            continue
        n_basho += 1
        entries = []  # (rank_value, side_order, list_order, division, entry)
        for div in DIVISIONS:
            p = banzuke_dir / f"{div}.json.gz"
            if not p.exists():
                continue
            data = read_json(p)
            for side in ("east", "west"):
                for i, e in enumerate(data.get(side) or []):
                    entries.append((e.get("rankValue") or 10**6, 0 if side == "east" else 1, i, div, e))
        entries.sort(key=lambda t: t[:3])
        for order, (rv, _, _, div, e) in enumerate(entries, 1):
            rid = e["rikishiID"]
            name, num, side = parse_rank(e.get("rank"))
            side = side or (e.get("side") or None)
            if rid not in known:
                extra.setdefault(rid, e.get("shikonaEn"))
            con.execute(
                "INSERT OR REPLACE INTO banzuke VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bid, rid, div, e.get("rank"), e.get("rankValue"), name, num, int(is_tsukedashi(e.get("rank"))), side, order,
                 e.get("shikonaEn"), e.get("wins"), e.get("losses"), e.get("absences")))
            for day, slot in enumerate(e.get("record") or [], 1):
                res = slot.get("result") or ""
                if res == "":
                    continue  # その日は取組なし
                fusen = int(res.startswith("fusen"))
                res = res.removeprefix("fusen").strip() if fusen else res
                opp = slot.get("opponentID") or None  # 0/欠落 -> NULL
                con.execute("INSERT OR REPLACE INTO bout VALUES (?,?,?,?,?,?,?,?)",
                            (bid, day, rid, opp, res, fusen, slot.get("kimarite") or None, div))
                if opp and opp not in known:
                    extra.setdefault(opp, slot.get("opponentShikonaEn"))
    for rid, name in extra.items():
        con.execute("INSERT OR IGNORE INTO rikishi (rikishi_id, shikona_en, in_master) VALUES (?,?,0)",
                    (rid, name))
    con.commit()
    con.close()
    tmp.replace(db_path)
    log(f"built {db_path} (basho with data: {n_basho}, rikishi not in master: {len(extra)})")
