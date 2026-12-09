"""build.py から呼ばれる後処理: 補正(corrections.csv)・関取の休場日数・部屋(星取表)。"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

DRAW_KIMARITE = {"itamiwake", "hikiwake"}  # 痛み分け・引き分け: result='draw' (勝敗に数えない)
SEKITORI = ("Makuuchi", "Juryo")
SCHEDULED_DAYS = 15

SCHEMA_EXTRA = """
CREATE TABLE corrections (
    basho_id TEXT NOT NULL, rikishi_id INTEGER NOT NULL, field TEXT NOT NULL,
    api_value TEXT, corrected_value TEXT, source TEXT, note TEXT
);
CREATE TABLE rikishi_basho_heya (
    basho_id TEXT NOT NULL, rikishi_id INTEGER NOT NULL,
    heya_jp TEXT NOT NULL,         -- 星取表の表記そのまま (略称。例: 二所関)
    heya_norm TEXT NOT NULL,       -- 表記ゆれを寄せた形 (例: 二所ノ関)
    shikona_jp TEXT,               -- 星取表上のその場所のシコ名 (漢字)
    age INTEGER,
    source TEXT NOT NULL,
    PRIMARY KEY (basho_id, rikishi_id)
);
CREATE TABLE rikishi_basho_shikona (
    basho_id TEXT NOT NULL, rikishi_id INTEGER NOT NULL, division TEXT NOT NULL,   -- 幕内・十両の全番付行と、星取表に載った幕下上位の行
    shikona_jp TEXT,               -- その場所の漢字シコ名 (出所が 'romaji' のときは NULL)
    source TEXT NOT NULL,          -- hositori: 星取表 / neighbour: 同じ力士の別場所 (ローマ字が同じ) / master: 力士マスタ / romaji: 漢字なし / manual: shikona_overrides.csv
    PRIMARY KEY (basho_id, rikishi_id)
);
CREATE TABLE heya_change (
    rikishi_id INTEGER NOT NULL, from_basho TEXT NOT NULL, to_basho TEXT NOT NULL,
    from_heya TEXT NOT NULL, to_heya TEXT NOT NULL
);
"""


def load_corrections(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["basho_id"] and not r["basho_id"].startswith("#")]


def apply_corrections(con: sqlite3.Connection, rows: list[dict], log=print) -> int:
    """API 値に補正を重ねる。API 値 (api_value) が現在値と違えば例外 (CSV が古い/誤り)。"""
    n = 0
    bout_fixes = []  # (basho, day, rikishi, note): 適用後に整合性を検査する
    for r in rows:
        b, rid, field = r["basho_id"], int(r["rikishi_id"]), r["field"]
        if field in ("wins", "losses", "absences"):
            cur = con.execute(f"SELECT {field}_api FROM banzuke WHERE basho_id=? AND rikishi_id=?", (b, rid)).fetchone()
            if cur is None or str(cur[0]) != r["api_value"]:
                raise RuntimeError(f"corrections.csv: {b}/{rid}/{field}: API値 {cur} が api_value={r['api_value']} と不一致")
            con.execute(f"UPDATE banzuke SET {field}=? WHERE basho_id=? AND rikishi_id=?",
                        (int(r["corrected_value"]), b, rid))
        else:
            m = re.fullmatch(r"bout\.day(\d+)\.result", field)
            if not m:
                raise RuntimeError(f"corrections.csv: 未対応の field {field}")
            day = int(m.group(1))
            cur = con.execute("SELECT result FROM bout WHERE basho_id=? AND day=? AND rikishi_id=?", (b, day, rid)).fetchone()
            if cur is None or cur[0] != r["api_value"]:
                raise RuntimeError(f"corrections.csv: {b}/{rid}/{field}: 現在値 {cur} が api_value={r['api_value']} と不一致")
            con.execute("UPDATE bout SET result=? WHERE basho_id=? AND day=? AND rikishi_id=?",
                        (r["corrected_value"], b, day, rid))
            bout_fixes.append((b, day, rid, r["note"]))
        con.execute("INSERT INTO corrections VALUES (?,?,?,?,?,?,?)",
                    (b, rid, field, r["api_value"], r["corrected_value"], r["source"], r["note"]))
        n += 1
    for b, day, rid, note in bout_fixes:
        check_bout_correction(con, b, day, rid, note)
    log(f"corrections applied: {n}")
    return n


def check_bout_correction(con: sqlite3.Connection, b: str, day: int, rid: int, note: str) -> None:
    """bout の補正が、対戦相手の行と両者の集計 (banzuke の勝敗) と矛盾していないことを確かめる。

    - 相手の同日の結果は反対 (win/loss) であること。双方 loss の場合は note に '[double-loss]' が必要。
    - 本人と相手の banzuke.wins/losses が bout の勝敗数 (引分・優勝決定戦を除く) と一致すること。
    """
    me = con.execute("SELECT opponent_id, result FROM bout WHERE basho_id=? AND day=? AND rikishi_id=?",
                     (b, day, rid)).fetchone()
    opp = me[0]
    other = con.execute("SELECT result FROM bout WHERE basho_id=? AND day=? AND rikishi_id=?", (b, day, opp)).fetchone()
    pair = {me[1], other[0] if other else None}
    if pair != {"win", "loss"}:
        if not (pair == {"loss"} and "[double-loss]" in note):
            raise RuntimeError(f"bout補正 {b} day{day} {rid} vs {opp}: 結果の組 {me[1]}/{other} が不整合 "
                               "(双方負けなら note に [double-loss] が必要)")
    for who in (rid, opp):
        got = con.execute("SELECT SUM(result='win'), SUM(result='loss') FROM bout WHERE basho_id=? AND rikishi_id=? "
                          "AND is_playoff=0", (b, who)).fetchone()
        agg = con.execute("SELECT wins, losses FROM banzuke WHERE basho_id=? AND rikishi_id=?", (b, who)).fetchone()
        if agg is None or (got[0] or 0, got[1] or 0) != tuple(agg):
            raise RuntimeError(f"bout補正 {b} day{day}: {who} の bout 勝敗 {got} が集計 {agg} と不一致")


def fix_sekitori_absences(con: sqlite3.Connection, log=print) -> dict:
    """幕内・十両の休場日数を 15 - 勝 - 負 - 引分 で求め直す。ただし引退した場所は API 値を保つ。

    - 取組予定は15日 (全期間、例外は集計して報告)。
    - 'その力士の最後の番付登場' かつ マスタの引退日が場所終了日以前 かつ 勝+負+引分+休 < 15
      なら引退(retired_in_basho=1)。足りない日数は retired_days に入れ、absences は API 値のまま。
    - それ以外で勝+負+引分+休 != 15 なら absences = 15 - 勝 - 負 - 引分。
    """
    last = dict(con.execute("SELECT rikishi_id, MAX(basho_id) FROM banzuke GROUP BY rikishi_id"))
    intai = dict(con.execute("SELECT rikishi_id, intai FROM rikishi WHERE intai IS NOT NULL"))
    end = dict(con.execute("SELECT basho_id, end_date FROM basho"))
    draws = {(b, r): n for b, r, n in con.execute(
        "SELECT basho_id, rikishi_id, COUNT(*) FROM bout WHERE result='draw' AND is_playoff=0 GROUP BY 1,2")}
    con.execute("UPDATE banzuke SET draws=(SELECT COUNT(*) FROM bout b WHERE b.basho_id=banzuke.basho_id AND "
                "b.rikishi_id=banzuke.rikishi_id AND b.result='draw' AND b.is_playoff=0)")
    rows = con.execute(
        "SELECT basho_id, rikishi_id, division, wins, losses, absences_api FROM banzuke WHERE division IN (?,?)",
        SEKITORI).fetchall()
    stats = Counter()
    changed_by_era = Counter()
    unexplained = []
    for b, rid, div, w, l, a_api in rows:
        d = draws.get((b, rid), 0)
        deficit = SCHEDULED_DAYS - w - l - d - (a_api or 0)
        retired = 0
        new_abs = a_api
        if deficit != 0:
            is_last = last[rid] == b
            ok_intai = rid in intai and intai[rid] <= end[b]
            if deficit > 0 and is_last and ok_intai:
                retired = 1
                stats["retired_in_basho"] += 1
            else:
                new_abs = SCHEDULED_DAYS - w - l - d
                if new_abs < 0:
                    stats["negative_kept_api"] += 1
                    unexplained.append((b, rid, div, w, l, a_api, d, "W+L+draws>15"))
                    new_abs = a_api
                else:
                    stats["absences_changed"] += 1
                    changed_by_era[b[:3]] += 1
                    if deficit > 0 and is_last:
                        stats["last_appearance_but_intai_missing_or_later"] += 1
                        unexplained.append((b, rid, div, w, l, a_api, d, "last appearance; intai=%s end=%s" % (intai.get(rid), end[b])))
        con.execute("UPDATE banzuke SET absences=?, retired_in_basho=?, retired_days=? WHERE basho_id=? AND rikishi_id=?",
                    (new_abs, retired, deficit if retired else None, b, rid))
    stats["sekitori_rows"] = len(rows)
    log(f"sekitori absences: {dict(stats)}; changed by decade: {dict(sorted(changed_by_era.items()))}")
    return {"stats": stats, "changed_by_era": changed_by_era, "unexplained": unexplained}


# 星取表は字数を詰めた略称で書かれている。確実なものだけ正式表記に直す (残りは表記そのまま)。
KNOWN_HEYA_ALIASES = {
    "二所関": "二所ノ関", "伊勢濱": "伊勢ヶ濱", "伊勢海": "伊勢ノ海", "佐渡嶽": "佐渡ヶ嶽", "千賀浦": "千賀ノ浦",
    "三保関": "三保ヶ関", "田子浦": "田子ノ浦", "高嶋": "高島", "錦嶋": "錦島",
}


def normalize_heya_names(counts: Counter) -> dict[str, str]:
    """略称・表記ゆれ (二所関/二所ノ関 など 'ノ'/'ヶ' の有無) を寄せる。

    'ノ' 'ヶ' を除いたキーが同じ名前をひとまとめにし、'ノ' を含む表記があればそれ、無ければ最頻の表記を採る。
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for name in counts:
        groups[re.sub("[ノヶ]", "", KNOWN_HEYA_ALIASES.get(name, name))].append(name)
    out = {}
    for names in groups.values():
        cands = [KNOWN_HEYA_ALIASES.get(n, n) for n in names]
        with_no = [n for n in cands if "ノ" in n]
        canon = max(with_no or cands, key=lambda n: counts.get(n, 0) + sum(counts[m] for m in names if KNOWN_HEYA_ALIASES.get(m, m) == n))
        for n in names:
            out[n] = canon
    return out


MARK_WIN, MARK_LOSS = "○□", "●■"


def add_heya(con: sqlite3.Connection, raw: Path, log=print) -> None:
    """sumo-hositori.com の星取表 (data/raw/hositori にキャッシュ済み) から幕内力士の部屋を取り込む。

    星取表は漢字シコ名なので名前では突き合わせず、東西別の並び順 (番付順) で対応づけ、
    星取 (○●) が bout の勝敗と一致する行だけを採用する。十両・幕下上位の表には部屋の列が無い。
    """
    import gzip

    from .hositori import INDEXES, parse_basho, parse_index
    d = raw / "hositori"
    if not d.exists():
        log("hositori cache not found: rikishi_basho_heya is empty")
        return
    idx: dict[str, str] = {}
    for rel in INDEXES:
        p = d / (rel.replace("/", "__") + ".gz")
        if p.exists():
            idx.update(parse_index(gzip.decompress(p.read_bytes()).decode("cp932", "replace")))
    stats = Counter()
    fail_reasons = Counter()
    found = []  # (basho, rikishi_id, heya, shikona_jp, age)
    bashos = [b for (b,) in con.execute("SELECT basho_id FROM basho WHERE has_data=1 ORDER BY 1")]
    for b in bashos:
        rel = idx.get(b)
        p = d / (rel.replace("/", "__") + ".gz") if rel else None
        if p is None or not p.exists():
            stats["basho_page_missing"] += 1
            continue
        rows = [r for r in parse_basho(gzip.decompress(p.read_bytes()).decode("cp932", "replace"))
                if r.division == "Makuuchi"]
        stats["basho_pages"] += 1
        for side in ("East", "West"):
            hr = [r for r in rows if r.side == side]
            br = con.execute("SELECT rikishi_id, rank_name, rank_number, wins, losses FROM banzuke WHERE basho_id=? AND "
                             "division='Makuuchi' AND side=? ORDER BY banzuke_order", (b, side)).fetchall()
            # 位置キー (階級名, 枚数) で対応づける。横綱・大関などは枚数が無いので同階級内の出現順
            ours: dict[tuple, list] = defaultdict(list)
            seen: Counter = Counter()
            for rid, rn, num, w, l in br:
                seen[rn] += 1
                ours[(rn, num if num is not None else seen[rn])].append((rid, w, l))
            side_ok, side_n = [], 0
            hkeys = Counter((r.rank_name, r.rank_number if r.rank_number is not None else r.ordinal) for r in hr)
            for r in hr:
                key = (r.rank_name, r.rank_number if r.rank_number is not None else r.ordinal)
                cands = ours.get(key, []) if hkeys[key] == 1 else []
                side_n += 1
                stats["makuuchi_rows"] += 1
                if len(cands) != 1:
                    fail_reasons["position_not_unique_or_missing"] += 1
                    continue
                rid, w, l = cands[0]
                bo = con.execute("SELECT SUM(result='win'), SUM(result='loss'), COUNT(*) FROM bout WHERE basho_id=? AND "
                                 "rikishi_id=? AND is_playoff=0 AND result IN ('win','loss')", (b, rid)).fetchone()
                hw = sum(r.marks.count(c) for c in MARK_WIN)
                hl = sum(r.marks.count(c) for c in MARK_LOSS)
                # 星取表の勝敗が、API 集計 (補正後) か bout のどちらかと一致すれば採用。
                # 両方と違う行は不採用 (API の record が1日欠ける場所があるため bout 単独では判定しない)
                if (hw, hl) == (w, l) or (bo[2] and (hw, hl) == (bo[0], bo[1])) or (r.wins, r.losses) == (w, l):
                    side_ok.append((b, rid, r.heya_jp, r.shikona_jp, r.age, r.heya_jp != ""))
                else:
                    fail_reasons["wl_mismatch"] += 1
            # 並びがずれている場所 (その側の一致率が低い) は丸ごと不採用にする安全弁
            if side_n and len(side_ok) / side_n < 0.8:
                fail_reasons["side_rejected_low_agreement"] += 1
                stats["rows_rejected_by_side_guard"] += len(side_ok)
                continue
            for b_, rid, h, sj, age, has in side_ok:
                if not has:
                    fail_reasons["no_heya_text"] += 1
                    continue
                found.append((b_, rid, h, sj, age))
    counts = Counter(h for _, _, h, _, _ in found)
    norm = normalize_heya_names(counts)
    dup = Counter((b, rid) for b, rid, *_ in found)
    if any(v > 1 for v in dup.values()):
        raise RuntimeError("duplicate heya rows: %s" % [k for k, v in dup.items() if v > 1][:5])
    con.executemany("INSERT INTO rikishi_basho_heya VALUES (?,?,?,?,?,?,'sumo-hositori.com')",
                    [(b, rid, h, norm[h], sj, age) for b, rid, h, sj, age in found])
    prev: dict[int, tuple[str, str]] = {}
    changes = 0
    for b, rid, h in con.execute("SELECT basho_id, rikishi_id, heya_norm FROM rikishi_basho_heya ORDER BY rikishi_id, basho_id").fetchall():
        if rid in prev and prev[rid][1] != h:
            con.execute("INSERT INTO heya_change VALUES (?,?,?,?,?)", (rid, prev[rid][0], b, prev[rid][1], h))
            changes += 1
        prev[rid] = (b, h)
    log(f"heya: {len(found)} rows stored; stats={dict(stats)}; rejected/notes={dict(fail_reasons)}; "
        f"distinct raw={len(counts)} norm={len(set(norm.values()))}; changes={changes}")


def _jp_shikona_from_master(sj: str | None) -> str | None:
    """マスタの 'shikona_jp' ('照ノ富士　春雄'、'川副(かわぞえ)') から、シコ名の部分だけを取り出す。"""
    if not sj or not isinstance(sj, str):
        return None
    name = re.split(r"[\u3000 ]", sj.strip())[0]
    name = re.sub(r"[（(].*?[）)]", "", name).strip()
    return name or None


def _romaji_key(x: str | None) -> str:
    return (x or "").rstrip("#").strip().lower()


def apply_shikona_overrides(con: sqlite3.Connection, path: Path | None, log=print) -> None:
    """手動の漢字シコ名 (shikona_overrides.csv) を rikishi_basho_shikona に入れる (source='manual'、既存行は上書き)。

    from_basho〜to_basho のその力士の全番付行 (段を問わない) が対象。漢字の出どころが無い力士や、星取表の誤記を直すのに使う。
    """
    import csv
    if path is None or not path.exists():
        return
    n = 0
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows = con.execute("SELECT basho_id, division FROM banzuke WHERE rikishi_id=? AND basho_id BETWEEN ? AND ?",
                               (int(r["rikishi_id"]), r["from_basho"], r["to_basho"])).fetchall()
            if not rows:
                log(f"shikona override matched no banzuke rows: {dict(r)}")
            con.executemany("INSERT OR REPLACE INTO rikishi_basho_shikona VALUES (?,?,?,?, 'manual')",
                            [(b, int(r["rikishi_id"]), d, r["shikona_jp"]) for b, d in rows])
            n += len(rows)
    log(f"shikona overrides: {n} rows")


def add_shikona_jp(con: sqlite3.Connection, raw: Path, log=print) -> None:
    """幕内・十両の番付行に漢字シコ名を付ける (表 rikishi_basho_shikona)。

    1. 星取表 (sumo-hositori) の幕内・十両の行。東西別に、幕内は (階級名, 枚数)、十両は (十両, 枚数) で番付と対応づけ、
       星取の勝敗が API 集計 (補正後) か bout と一致した行だけ採用 (部屋の取り込みと同じ検証)。
       十両の星取表には部屋の列が無いので、十両はシコ名だけ。
    2. 名前の整合性ガード: 同じ力士の前後の場所でローマ字シコ名が同じなのに漢字が全て違う行は、対応づけの誤りとみて捨てる。
    3. 残りの行の補完 (順に): (a) 同じ力士の別場所の星取表の漢字 (ローマ字が同じ場所のうち最も近いもの)、
       (b) 力士マスタの漢字 (マスタのローマ字が、その場所のローマ字シコ名で始まる場合だけ)、(c) ローマ字のまま。
    """
    import gzip

    from .hositori import INDEXES, parse_basho, parse_index
    d = raw / "hositori"
    if not d.exists():
        log("hositori cache not found: rikishi_basho_shikona is empty")
        return
    idx: dict[str, str] = {}
    for rel in INDEXES:
        p = d / (rel.replace("/", "__") + ".gz")
        if p.exists():
            idx.update(parse_index(gzip.decompress(p.read_bytes()).decode("cp932", "replace")))
    stats = Counter()
    found: dict[tuple, tuple] = {}   # (basho, rid) -> (division, shikona_jp)
    bashos = [b for (b,) in con.execute("SELECT basho_id FROM basho WHERE has_data=1 ORDER BY 1")]
    for b in bashos:
        rel = idx.get(b)
        p = d / (rel.replace("/", "__") + ".gz") if rel else None
        if p is None or not p.exists():
            stats["basho_page_missing"] += 1
            continue
        rows = parse_basho(gzip.decompress(p.read_bytes()).decode("cp932", "replace"))
        for division in ("Makuuchi", "Juryo", "Makushita"):   # 幕下は星取表に上位だけが載る (枚数で対応づけ、並び順は使わない)
            for side in ("East", "West"):
                hr = [r for r in rows if r.division == division and r.side == side]
                br = con.execute("SELECT rikishi_id, rank_name, rank_number, wins, losses FROM banzuke WHERE basho_id=? AND "
                                 "division=? AND side=? ORDER BY banzuke_order", (b, division, side)).fetchall()
                ours: dict[tuple, list] = defaultdict(list)
                seen: Counter = Counter()
                for rid, rn, num, w, l in br:
                    seen[rn] += 1
                    ours[(rn, num if num is not None else seen[rn])].append((rid, w, l))
                hkeys = Counter((r.rank_name, r.rank_number if r.rank_number is not None else r.ordinal) for r in hr)
                positional = len(hr) == len(br) and division != "Makushita"   # 同じ側の行数が同じなら、張出などで枚数が重複・欠落していても並び順で対応づけられる
                ok_rows, n_side = [], 0
                for i, r in enumerate(hr):
                    if division == "Makushita" and r.rank_number is None:
                        # 幕下の枚数なしの行 (「幕下十五枚目格付出」など)。並び順で枚数を補うと隣の枚数の力士と取り違える
                        # (202209 東幕下16 西乃龍が付出の川副と対応づいた。勝敗も同じ 4-3 で検証をすり抜けた) ので使わない
                        stats["Makushita_unnumbered_skipped"] += 1
                        continue
                    key = (r.rank_name, r.rank_number if r.rank_number is not None else r.ordinal)
                    n_side += 1
                    stats[f"{division}_page_rows"] += 1
                    cands = ours.get(key, []) if hkeys[key] == 1 else []
                    if len(cands) != 1 and positional:
                        cands = [(br[i][0], br[i][3], br[i][4])]
                        stats[f"{division}_matched_by_order"] += 1
                    if len(cands) != 1:
                        stats[f"{division}_position_not_unique_or_missing"] += 1
                        continue
                    rid, w, l = cands[0]
                    bo = con.execute("SELECT SUM(result='win'), SUM(result='loss'), COUNT(*) FROM bout WHERE basho_id=? AND rikishi_id=? "
                                     "AND is_playoff=0 AND result IN ('win','loss')", (b, rid)).fetchone()
                    hw = sum(r.marks.count(c) for c in MARK_WIN)
                    hl = sum(r.marks.count(c) for c in MARK_LOSS)
                    if (hw, hl) == (w, l) or (bo[2] and (hw, hl) == (bo[0], bo[1])) or (r.wins, r.losses) == (w, l):
                        ok_rows.append((rid, r.shikona_jp))
                    else:
                        stats[f"{division}_wl_mismatch"] += 1
                if n_side and len(ok_rows) / n_side < 0.8:
                    stats[f"{division}_side_rejected"] += 1
                    continue
                for rid, sj in ok_rows:
                    if sj:
                        found[(b, rid)] = (division, sj)
    # 番付行 (幕内・十両) と、同じ力士の前後の場所
    bz = pd_rows = con.execute("SELECT basho_id, rikishi_id, division, shikona_en_at_basho FROM banzuke WHERE division IN ('Makuuchi','Juryo') "
                               "ORDER BY rikishi_id, basho_id").fetchall()
    allrows = con.execute("SELECT basho_id, rikishi_id, shikona_en_at_basho FROM banzuke ORDER BY rikishi_id, basho_id").fetchall()
    romaji = {(b, r): _romaji_key(n) for b, r, n in allrows}
    by_rid: dict[int, list[str]] = defaultdict(list)
    for b, r, _ in allrows:
        by_rid[r].append(b)
    # 名前の整合性ガード
    dropped = 0
    dropped_list = []
    for (b, rid), (div, sj) in list(found.items()):
        same = [(bb, found[(bb, rid)][1]) for bb in by_rid[rid] if bb != b and (bb, rid) in found and romaji[(bb, rid)] == romaji[(b, rid)]]
        if same and all(x != sj for _, x in same) and len({x for _, x in same}) == 1 and len(same) >= 2:
            del found[(b, rid)]
            dropped += 1
            dropped_list.append((b, rid, sj))
    stats["dropped_by_name_guard"] = dropped
    master = {r: _jp_shikona_from_master(sj) for r, sj in con.execute("SELECT rikishi_id, shikona_jp FROM rikishi")}
    master_en = dict(con.execute("SELECT rikishi_id, shikona_en FROM rikishi"))
    out = []
    for b, rid, div, en in bz:
        k = (b, rid)
        if k in found:
            out.append((b, rid, div, found[k][1], "hositori"))
            stats["source_hositori"] += 1
            continue
        rk = romaji[k]
        cand = [bb for bb in by_rid[rid] if bb != b and (bb, rid) in found and romaji[(bb, rid)] == rk]
        if cand:
            pos = {bb: i for i, bb in enumerate(by_rid[rid])}
            near = min(cand, key=lambda bb: abs(pos[bb] - pos[b]))
            out.append((b, rid, div, found[(near, rid)][1], "neighbour"))
            stats["source_neighbour"] += 1
            continue
        me, mj = master_en.get(rid), master.get(rid)
        if mj and me and (_romaji_key(me) == rk or _romaji_key(me).startswith(rk + " ")):
            out.append((b, rid, div, mj, "master"))
            stats["source_master"] += 1
            continue
        out.append((b, rid, div, None, "romaji"))
        stats["source_romaji"] += 1
    # 幕下上位: 星取表で対応づけできた行だけを入れる (補完はしない)。関取経験のない幕下力士の漢字の出どころ
    for (b, rid), (div, sj) in sorted(found.items()):
        if div == "Makushita":
            out.append((b, rid, div, sj, "hositori"))
            stats["source_hositori_makushita"] += 1
    con.executemany("INSERT INTO rikishi_basho_shikona VALUES (?,?,?,?,?)", out)
    tot = Counter(d for _, _, d, _, _ in out)
    kj = Counter(d for _, _, d, s_, _ in out if s_ is not None)
    if dropped_list:
        log(f"shikona_jp name-guard dropped: {dropped_list}")
    log(f"shikona_jp: {dict(stats)}; kanji coverage Makuuchi {kj['Makuuchi']}/{tot['Makuuchi']}, Juryo {kj['Juryo']}/{tot['Juryo']}")
