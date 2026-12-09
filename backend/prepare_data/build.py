"""data/raw (キャッシュ済み生JSON) から SQLite (data/sumo.db) を再構築する。ネットワーク不使用。"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from .enrich import (DRAW_KIMARITE, SCHEMA_EXTRA, add_heya, add_shikona_jp, apply_corrections, apply_shikona_overrides, fix_sekitori_absences,
                     load_corrections)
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
    wins INTEGER, losses INTEGER, absences INTEGER,   -- corrections.csv 等の補正後 (absences は関取のみ再計算)
    wins_api INTEGER, losses_api INTEGER, absences_api INTEGER,   -- API の値そのまま
    draws INTEGER NOT NULL DEFAULT 0,  -- 引分・痛み分けの数 (bout.result='draw', 優勝決定戦除く)。wins/losses/absences には含まれない
    retired_in_basho INTEGER NOT NULL DEFAULT 0,  -- 1: 関取でこの場所が最後の登場、かつ引退日が場所終了以前、かつ日数が足りない
    retired_days INTEGER,          -- 上のとき 15 - 勝 - 負 - 引分 - 休(API) (休場ではなく引退による欠場日数)
    PRIMARY KEY (basho_id, rikishi_id)
);
CREATE TABLE bout (
    basho_id TEXT NOT NULL, day INTEGER NOT NULL, rikishi_id INTEGER NOT NULL,
    opponent_id INTEGER,           -- 休場(absent)は NULL
    result TEXT NOT NULL,          -- win/loss/draw/absent (draw: kimarite が itamiwake/hikiwake。勝敗に数えない。API の 'fusen win'/'fusen loss' は win/loss + fusen=1 に正規化)
    is_playoff INTEGER NOT NULL,   -- 1: day>15 (優勝決定戦など。W-L 集計には含めない)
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


def _txt(x):
    """マスタの空文字・'-' プレースホルダを NULL に。"""
    if x is None:
        return None
    x = str(x).strip()
    return None if x in ("", "-") else x


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def build(raw: Path, db_path: Path, log=print, corrections_path: Path | None = None) -> None:
    corrections_path = corrections_path or Path(__file__).resolve().parent.parent / "corrections.csv"
    tmp = db_path.with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    con.executescript(SCHEMA_EXTRA)

    # --- rikishi master
    master_path = raw / "rikishis" / "rikishis.json.gz"
    master = read_json(master_path) if master_path.exists() else []
    for r in master:
        con.execute(
            "INSERT OR REPLACE INTO rikishi VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1)",
            (r["id"], _txt(r.get("shikonaEn")), _txt(r.get("shikonaJp")), _txt(r.get("heya")),
             (_txt(r.get("birthDate")) or "")[:10] or None, _txt(r.get("shusshin")),
             _num(r.get("height")) or None, _num(r.get("weight")) or None,
             _txt(r.get("debut")), (_txt(r.get("intai")) or "")[:10] or None,
             r.get("sumodbId"), r.get("nskId")))
    known = {r["id"] for r in master}

    # --- basho / banzuke / bout
    state_path = raw / "state.json"
    final_ids = set(json.loads(state_path.read_text()).get("final", [])) if state_path.exists() else set()
    missing_meta = sorted(b for b in final_ids if not (raw / "basho" / f"{b}.json.gz").exists())
    if missing_meta:
        raise RuntimeError(f"state.json で確定済みなのにキャッシュが無い場所: {missing_meta}")

    extra: dict[int, str] = {}  # マスタに無い力士: id -> shikona
    remaps: list[tuple[str, int, int, str]] = []  # (basho, 元ID, 置換先ID, 種別)
    unmatched: set[tuple[str, int]] = set()
    n_basho = 0
    for meta_path in sorted((raw / "basho").glob("*.json.gz")):
        bid = meta_path.name.split(".")[0]
        meta = read_json(meta_path)
        start, end = _parse_date(meta.get("startDate")), _parse_date(meta.get("endDate"))
        banzuke_dir = raw / "banzuke" / bid
        has_data = int(end is not None and banzuke_dir.exists())
        if end is not None and not has_data and bid in final_ids:
            raise RuntimeError(f"{bid}: 開催済みなのに番付キャッシュが無い")
        con.execute("INSERT INTO basho VALUES (?,?,?,?,?)",
                    (bid, start and start.isoformat(), end and end.isoformat(),
                     meta.get("location") or None, has_data))
        if not has_data:
            continue
        n_basho += 1
        entries = []  # (division index, rank_value, side_order, list_order, division, entry)
        for di, div in enumerate(DIVISIONS):
            p = banzuke_dir / f"{div}.json.gz"
            if not p.exists():
                raise RuntimeError(f"{bid}: {div}.json.gz が無い (取得が不完全。fetch を再実行)")
            data = read_json(p)
            for side in ("east", "west"):
                for i, e in enumerate(data.get(side) or []):
                    e = dict(e, _list_side="East" if side == "east" else "West")
                    entries.append((di, e.get("rankValue") or 10**6, 0 if side == "east" else 1, i, div, e))
        if not entries:
            raise RuntimeError(f"{bid}: 開催日付ありだが6階級の番付がすべて空 (未公開の応答を保存した可能性。fetch --force で再取得)")
        entries.sort(key=lambda t: t[:4])
        in_banzuke = {t[5]["rikishiID"] for t in entries}
        by_name: dict[str, set[int]] = {}
        for t in entries:
            by_name.setdefault((t[5].get("shikonaEn") or "").rstrip("#").strip(), set()).add(t[5]["rikishiID"])

        # --- 対戦相手IDの補正 (2パス)。番付内の力士の ID/シコ名と、相手側の記録 (鏡) を突き合わせる。
        bz_name = {t[5]["rikishiID"]: (t[5].get("shikonaEn") or "").rstrip("#").strip() for t in entries}
        slots = []  # (力士, 日, スロット) 取組のあるスロットのみ
        for t in entries:
            for day, slot in enumerate(t[5].get("record") or [], 1):
                if slot.get("opponentID") and slot.get("result") not in ("", "absent"):
                    slots.append((t[5]["rikishiID"], day, slot))

        def mirror_of(owner, day, faced):
            return faced.get((day, owner), set()) & in_banzuke

        # パス1: 番付に載っていない幽霊ID (202503 の 9036 等) を実在力士に付け替える。
        #   (1) その日 owner と当たったと相手側が記録している力士が一意ならそれ (綴り違いにも強い)
        #   (2) なければ同シコ名 ('#' 除く) の番付内の力士が一意ならそれ
        raw_faced: dict[tuple[int, int], set[int]] = {}
        for rid, day, slot in slots:
            raw_faced.setdefault((day, slot["opponentID"]), set()).add(rid)
        fixed: dict[tuple[int, int], int] = {}
        for rid, day, slot in slots:
            opp = slot["opponentID"]
            if opp not in in_banzuke:
                cands = mirror_of(rid, day, raw_faced)
                if len(cands) != 1:
                    cands = by_name.get((slot.get("opponentShikonaEn") or "").rstrip("#").strip(), set())
                if len(cands) == 1 and next(iter(cands)) != rid:
                    new = next(iter(cands))
                    remaps.append((bid, opp, new, "phantom"))
                    opp = new
            fixed[(rid, day)] = opp

        # パス2: 番付内の別人IDが振られている場合 (202503: 実在の 598 'Soga' が ID 466 で現れる)。
        #   スロットのシコ名が、そのIDの番付上のシコ名と異なる場合だけ対象。名前が一致するスロット
        #   (466 'Souga' 本人の記録など) は絶対に触らない。補正後の記録で鏡を引き、一意に別の力士を
        #   指し、かつ元の相手の記録が owner を指していないときだけ付け替える。
        fixed_faced: dict[tuple[int, int], set[int]] = {}
        for (rid, day), opp in fixed.items():
            fixed_faced.setdefault((day, opp), set()).add(rid)
        for rid, day, slot in slots:
            opp = fixed[(rid, day)]
            sname = (slot.get("opponentShikonaEn") or "").rstrip("#").strip()
            if opp not in in_banzuke or not sname or sname == bz_name.get(opp):
                continue
            if fixed.get((opp, day)) == rid:
                continue
            cands = mirror_of(rid, day, fixed_faced)
            if len(cands) != 1:
                cands = by_name.get(sname, set())
            if len(cands) == 1 and next(iter(cands)) not in (rid, opp):
                new = next(iter(cands))
                remaps.append((bid, opp, new, "in_banzuke"))
                fixed[(rid, day)] = new

        for order, (_, rv, _, _, div, e) in enumerate(entries, 1):
            rid = e["rikishiID"]
            name, num, side = parse_rank(e.get("rank"))
            td = is_tsukedashi(e.get("rank"))
            if side is None:
                side = e["_list_side"]  # 'Makushita 60' のように東西が無い表記は所属リストから
                if num is not None and div == "Makushita" and not td:
                    td = True  # 東西なしの幕下番付は付出 (API が TD を付け忘れたもの)
            if rid not in known:
                extra.setdefault(rid, e.get("shikonaEn"))
            con.execute(
                "INSERT OR REPLACE INTO banzuke (basho_id, rikishi_id, division, rank_raw, rank_value, rank_name,"
                " rank_number, tsukedashi, side, banzuke_order, shikona_en_at_basho, wins, losses, absences)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bid, rid, div, e.get("rank"), e.get("rankValue"), name, num, int(td), side, order,
                 e.get("shikonaEn"), e.get("wins"), e.get("losses"), e.get("absences")))
            for day, slot in enumerate(e.get("record") or [], 1):
                res = slot.get("result") or ""
                if res == "":
                    continue  # その日は取組なし
                fusen = int(res.startswith("fusen"))
                res = res.removeprefix("fusen").strip() if fusen else res
                if res == "absent":
                    # 202503 以降 API は休場スロットに実在しない相手ID(7402)を入れる。常に NULL にする
                    opp, kim = None, None
                else:
                    opp = slot.get("opponentID") or None  # 0/欠落 -> NULL
                    if opp:
                        opp = fixed[(rid, day)]
                    kim = slot.get("kimarite") or None
                    if kim in DRAW_KIMARITE and res in ("win", "loss"):
                        res = "draw"  # 痛み分け等。API の集計 (勝敗) にも含まれていない
                con.execute("INSERT OR REPLACE INTO bout VALUES (?,?,?,?,?,?,?,?,?)",
                            (bid, day, rid, opp, res, int(day > 15), fusen, kim, div))
                if opp and opp not in known:
                    extra.setdefault(opp, slot.get("opponentShikonaEn"))
                    if opp not in in_banzuke:
                        unmatched.add((bid, opp))
    for rid, name in extra.items():
        con.execute("INSERT OR IGNORE INTO rikishi (rikishi_id, shikona_en, in_master) VALUES (?,?,0)",
                    (rid, name))
    con.execute("UPDATE banzuke SET wins_api=wins, losses_api=losses, absences_api=absences")
    apply_corrections(con, load_corrections(corrections_path), log)
    fix_sekitori_absences(con, log)
    add_heya(con, raw, log)
    add_shikona_jp(con, raw, log)
    apply_shikona_overrides(con, corrections_path.parent / "shikona_overrides.csv", log)
    con.commit()
    con.close()
    tmp.replace(db_path)
    log(f"built {db_path} (basho with data: {n_basho}, rikishi not in master: {len(extra)})")
    by_kind = {k: sum(1 for r in remaps if r[3] == k) for k in ("phantom", "in_banzuke")}
    log(f"opponent id remaps (bouts): phantom={by_kind['phantom']}, in_banzuke={by_kind['in_banzuke']}; "
        f"unmatched opponents not in that basho's banzuke: {len(unmatched)} pairs")
