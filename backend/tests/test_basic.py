import datetime as dt
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prepare_data.build import is_tsukedashi, parse_rank
from collections import Counter

from prepare_data.build import build
from prepare_data.enrich import apply_corrections, fix_sekitori_absences, normalize_heya_names
from prepare_data.hositori import hositori_targets, page_basho_id, parse_basho, parse_index, parse_record
from prepare_data.fetch import DIVISIONS, _write_json, basho_ids, is_final, next_basho


class ParseRankTest(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(parse_rank("Maegashira 1 East"), ("Maegashira", 1, "East"))
        self.assertEqual(parse_rank("Makushita 14 West"), ("Makushita", 14, "West"))

    def test_no_number_or_side(self):
        self.assertEqual(parse_rank("Yokozuna East"), ("Yokozuna", None, "East"))
        self.assertEqual(parse_rank("Yokozuna"), ("Yokozuna", None, None))

    def test_tsukedashi(self):
        self.assertEqual(parse_rank("Makushita 60 TD"), ("Makushita", 60, None))
        self.assertTrue(is_tsukedashi("Makushita 60 TD"))
        self.assertFalse(is_tsukedashi("Makushita 60 East"))

    def test_empty(self):
        self.assertEqual(parse_rank(""), (None, None, None))
        self.assertEqual(parse_rank(None), (None, None, None))


class FinalityTest(unittest.TestCase):
    today = dt.date(2026, 11, 29)

    def test_finished_long_ago(self):
        self.assertTrue(is_final("202409", {"endDate": "2024-09-22T00:00:00Z"}, self.today))

    def test_just_ended_not_settled(self):
        m = {"endDate": "2026-11-22T00:00:00Z"}
        self.assertFalse(is_final("202611", m, dt.date(2026, 11, 23)))
        self.assertTrue(is_final("202611", m, dt.date(2026, 11, 25)))

    def test_empty_basho(self):
        empty = {"date": "", "endDate": "0001-01-01T00:00:00Z"}
        self.assertTrue(is_final("201103", empty, self.today))   # 中止: 過去
        self.assertFalse(is_final("202611", empty, self.today))  # 今月は未確定
        self.assertFalse(is_final("202701", empty, self.today))  # 未来
        self.assertFalse(is_final("202409", empty, self.today))  # 過去でも既知の中止でなければ再試行
        self.assertTrue(is_final("202005", empty, self.today))   # 既知の中止

    def test_next_basho(self):
        self.assertEqual(next_basho(dt.date(2026, 11, 29)), "202701")
        self.assertEqual(next_basho(dt.date(2026, 10, 1)), "202611")
        self.assertEqual(next_basho(dt.date(2026, 11, 1)), "202701")

    def test_basho_ids(self):
        self.assertEqual(basho_ids("202409", "202503"), ["202409", "202411", "202501", "202503"])


def _slot(result="", opp=0, name="", kim=""):
    return {"result": result, "opponentID": opp, "opponentShikonaEn": name, "kimarite": kim}


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        raw = Path(self.tmp.name) / "raw"
        _write_json(raw / "basho" / "202503.json.gz",
                    {"date": "202503", "startDate": "2025-03-09T00:00:00Z",
                     "endDate": "2025-03-23T00:00:00Z", "location": "x"})
        rows = {d: {"east": [], "west": None} for d in DIVISIONS}
        # rank_value が階級間で重なるケース (Makushita 101 = Sandanme 1 相当) も含める
        rows["Makushita"]["east"] = [
            {"side": "East", "rikishiID": 1, "shikonaEn": "A", "rankValue": 801, "rank": "Makushita 100 East",
             "wins": 1, "losses": 0, "absences": 0,
             "record": [_slot("win", 9036, "Ghost", "oshidashi"), _slot("absent", 7402, "", "")]},
            {"side": "East", "rikishiID": 3, "shikonaEn": "C", "rankValue": 760, "rank": "Makushita 60",
             "wins": 0, "losses": 0, "absences": 0, "record": []}]
        rows["Sandanme"]["east"] = [
            {"side": "East", "rikishiID": 2, "shikonaEn": "Ghost#", "rankValue": 801, "rank": "Sandanme 1 East",
             "wins": 0, "losses": 1, "absences": 0,
             "record": [_slot("loss", 1, "A", "oshidashi")] + [_slot()] * 14 + [_slot("win", 1, "A", "yorikiri")]}]
        for d, v in rows.items():
            _write_json(raw / "banzuke" / "202503" / f"{d}.json.gz", v)
        # マスタ: '-' は NULL になる
        _write_json(raw / "rikishis" / "rikishis.json.gz",
                    [{"id": i, "shikonaEn": n, "heya": "-", "shusshin": "-"} for i, n in ((1, "A"), (2, "Ghost"), (3, "C"))])
        self.db = Path(self.tmp.name) / "t.db"
        build(raw, self.db, log=lambda *_: None, corrections_path=Path(self.tmp.name) / "none.csv")
        self.con = sqlite3.connect(self.db)

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def test_order_never_goes_back_in_division(self):
        idx = {d: i for i, d in enumerate(DIVISIONS)}
        divs = [idx[r[0]] for r in self.con.execute("select division from banzuke order by banzuke_order")]
        self.assertEqual(divs, sorted(divs))

    def test_absent_is_null(self):
        self.assertEqual(self.con.execute(
            "select opponent_id, kimarite from bout where result='absent'").fetchall(), [(None, None)])

    def test_phantom_remap(self):
        # 9036 は番付に無く、同シコ名 'Ghost#' (id 2) に付け替わる
        self.assertEqual(self.con.execute(
            "select opponent_id from bout where rikishi_id=1 and day=1").fetchone(), (2,))
        self.assertEqual(self.con.execute("select count(*) from rikishi where rikishi_id=9036").fetchone(), (0,))

    def test_playoff_and_tsukedashi_and_master_dash(self):
        self.assertEqual(self.con.execute("select is_playoff from bout where day=16").fetchone(), (1,))
        self.assertEqual(self.con.execute(
            "select tsukedashi, side from banzuke where rikishi_id=3").fetchone(), (1, "East"))
        self.assertEqual(self.con.execute("select heya, shusshin from rikishi where rikishi_id=1").fetchone(),
                         (None, None))


class RemapShapeTest(unittest.TestCase):
    """202503 の形: 実在の A(466 'Souga') が他人の記録では幽霊 P(9038 'Souga') として現れ、
    別人 B(598 'Soga') が A のID(466) とシコ名 'Soga' で現れる。A 自身の記録は正しい。"""

    def test_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            _write_json(raw / "basho" / "202503.json.gz",
                        {"date": "202503", "startDate": "2025-03-09T00:00:00Z",
                         "endDate": "2025-03-23T00:00:00Z"})

            def ent(rid, name, rank, rv, rec):
                return {"side": "East", "rikishiID": rid, "shikonaEn": name, "rankValue": rv,
                        "rank": rank, "wins": 0, "losses": 0, "absences": 0, "record": rec}
            A, B, X, Y = 466, 598, 594, 402
            rows = {d: {"east": [], "west": []} for d in DIVISIONS}
            rows["Jonidan"]["east"] = [
                # A の記録は正しい: 7日目に Y と当たる
                ent(A, "Souga", "Jonidan 59 East", 959, [_slot()] * 6 + [_slot("win", Y, "Yname", "oshidashi")]),
                ent(B, "Soga", "Jonidan 100 East", 1000, [_slot("win", X, "Xname", "yorikiri")]),
                # Y は A を幽霊ID 9038 + 本名 'Souga' で記録
                ent(Y, "Yname", "Jonidan 10 East", 910, [_slot()] * 6 + [_slot("loss", 9038, "Souga", "oshidashi")]),
                # X は B を A のID と B の名前 'Soga' で記録
                ent(X, "Xname", "Jonidan 20 East", 920, [_slot("loss", A, "Soga", "yorikiri")]),
            ]
            for d, v in rows.items():
                _write_json(raw / "banzuke" / "202503" / f"{d}.json.gz", v)
            db = Path(tmp) / "t.db"
            build(raw, db, log=lambda *_: None, corrections_path=Path(tmp) / "none.csv")
            con = sqlite3.connect(db)
            q = lambda sql: con.execute(sql).fetchall()
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={A}"), [(Y,)])  # 触らない
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={Y}"), [(A,)])  # 幽霊 -> A
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={X}"), [(B,)])  # A のID -> B
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={B}"), [(X,)])
            con.close()


def _marks_table(marks, opps=None):
    top = "".join(f"<td>{m}</td>" for m in marks)
    bottom = "".join(f"<td>{o}</td>" for o in (opps or []))
    return f"<table border='0' class='hosi'><tr>{top}</tr><tr>{bottom}</tr></table>"


HOSITORI_HTML = (
    "<b>幕内</b><tr><td>"
    "<table class='hosi' border='1'>"
    "<tr><td>横<br><br>綱</td><td>豊昇龍</td><td>立<br>浪<br><br>26</td><td>" + _marks_table("○●●●■やややややややややや") + "</td>"
    "<td>１勝４敗<br><br>１０休</td></tr>"
    "<tr><td title='x' class='sansho'>前<br>頭<br>１</td><td>安青錦</td><td>安<br>治<br>川<br>21</td><td>"
    + _marks_table("○●○○○●○○○○○○○●●") + "</td><td>１１勝４敗</td></tr>"
    "</table></td><td>"
    "<table class='hosi' border='1'>"
    "<tr><td>前<br>頭<br>１</td><td>琴櫻</td><td>佐<br>渡<br>嶽<br>27</td><td>" + _marks_table("●○") + "</td><td>８勝７敗</td></tr>"
    "</table></td></tr>"
    "<b>十両</b><tr><td>"
    "<table class='hosi' border='1'>"
    "<tr><td>十<br>両<br>１</td><td>錦　木</td><td>" + _marks_table("●●●●○○○○○○●○●●○") + "</td><td>８勝７敗</td></tr>"
    "</table></td><td><table class='hosi' border='1'></table></td></tr>"
)


class HositoriTest(unittest.TestCase):
    def test_parse_rows(self):
        rows = parse_basho(HOSITORI_HTML)
        mk = [r for r in rows if r.division == "Makuuchi"]
        self.assertEqual([(r.rank_name, r.rank_number, r.side, r.shikona_jp, r.heya_jp, r.age) for r in mk],
                         [("Yokozuna", None, "East", "豊昇龍", "立浪", 26),
                          ("Maegashira", 1, "East", "安青錦", "安治川", 21),
                          ("Maegashira", 1, "West", "琴櫻", "佐渡嶽", 27)])
        self.assertEqual((mk[0].wins, mk[0].losses, mk[0].absences), (1, 4, 10))
        ju = [r for r in rows if r.division == "Juryo"]
        self.assertEqual((ju[0].shikona_jp, ju[0].heya_jp, ju[0].rank_number), ("錦木", "", 1))

    def test_record_and_index(self):
        self.assertEqual(parse_record("全休"), (0, 0, 15))
        self.assertEqual(parse_record("８勝７敗"), (8, 7, 0))
        self.assertEqual(parse_record("３－５"), (3, 5, None))
        self.assertEqual(page_basho_id("../S30/S33-3.html"), ("195803", "S30/S33-3.html"))
        self.assertEqual(page_basho_id("R0/R7-7.html"), ("202507", "R0/R7-7.html"))
        self.assertEqual(parse_index("<a href='../H1/H17-1.html'>x</a><a href='retro.html'>"), {"200501": "H1/H17-1.html"})

    def test_targets_only_final_basho(self):
        idx = {"202607": "R0/R8-7.html", "202609": "R0/R8-9.html", "202611": "R0/R8-11.html", "202701": "R0/R9-1.html"}
        final = {"202607", "202609"}  # 202611 開催中/未確定、202701 未来
        self.assertEqual(hositori_targets(idx, final, "202601", "202701"), ["202607", "202609"])
        self.assertEqual(hositori_targets(idx, final, "202608", "202701"), ["202609"])
        self.assertEqual(hositori_targets(idx, final | {"202611", "202701"}, "202601", "202611"),
                         ["202607", "202609", "202611"])

    def test_normalize_heya(self):
        norm = normalize_heya_names(Counter({"二所関": 5, "二所ノ関": 2, "立浪": 9}))
        self.assertEqual(norm["二所関"], "二所ノ関")
        self.assertEqual(norm["立浪"], "立浪")
        from prepare_data.enrich import KNOWN_HEYA_ALIASES
        self.assertEqual(normalize_heya_names(Counter({"三保関": 3}))["三保関"], KNOWN_HEYA_ALIASES["三保関"])


class ShikonaJpTest(unittest.TestCase):
    """add_shikona_jp: 星取表からの対応づけ (幕内・十両)、別場所・マスタによる補完、ローマ字のままの行。"""

    def test_match_and_fallbacks(self):
        import gzip
        from prepare_data.enrich import SCHEMA_EXTRA, _jp_shikona_from_master, add_shikona_jp
        self.assertEqual(_jp_shikona_from_master("照ノ富士　春雄"), "照ノ富士")
        self.assertEqual(_jp_shikona_from_master("川副(かわぞえ)"), "川副")
        self.assertIsNone(_jp_shikona_from_master(None))
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            d = raw / "hositori"
            d.mkdir()
            (d / "era__R0.html.gz").write_bytes(gzip.compress("<a href='R0/R7-7.html'>x</a>".encode("cp932")))
            (d / "R0__R7-7.html.gz").write_bytes(gzip.compress(HOSITORI_HTML.encode("cp932")))
            con = sqlite3.connect(":memory:")
            con.executescript("""
            CREATE TABLE basho (basho_id, has_data);
            CREATE TABLE banzuke (basho_id, rikishi_id, division, rank_name, rank_number, side, banzuke_order, wins, losses, shikona_en_at_basho);
            CREATE TABLE bout (basho_id, day, rikishi_id, result, is_playoff);
            CREATE TABLE rikishi (rikishi_id, shikona_jp, shikona_en);
            """ + SCHEMA_EXTRA)
            con.executemany("INSERT INTO basho VALUES (?,1)", [("202505",), ("202507",), ("202509",)])
            rows = [  # 202507: ページと対応する行 (勝敗がページの星取と一致)
                ("202507", 1, "Makuuchi", "Yokozuna", 1, "East", 1, 1, 4, "Hoshoryu"),
                ("202507", 2, "Makuuchi", "Maegashira", 1, "East", 2, 11, 4, "Aonishiki"),
                ("202507", 3, "Makuuchi", "Maegashira", 1, "West", 3, 8, 7, "Kotozakura"),
                ("202507", 4, "Juryo", "Juryo", 1, "East", 4, 8, 7, "Nishikigi"),
                # 同じ力士の別場所: ローマ字が同じ -> 'neighbour'、違う -> マスタ、マスタも合わない -> 'romaji'
                ("202509", 4, "Makuuchi", "Maegashira", 5, "East", 1, 8, 7, "Nishikigi"),
                ("202505", 4, "Juryo", "Juryo", 2, "East", 1, 8, 7, "Nishikigi"),
                ("202509", 5, "Juryo", "Juryo", 3, "East", 2, 8, 7, "Newname"),
                ("202509", 6, "Juryo", "Juryo", 4, "East", 3, 8, 7, "Unknown")]
            con.executemany("INSERT INTO banzuke VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            con.executemany("INSERT INTO rikishi VALUES (?,?,?)", [(5, "新名　太郎", "Newname Taro"), (6, "不明", "Different Name")])
            add_shikona_jp(con, raw, log=lambda *_: None)
            got = {(b, r): (sj, src) for b, r, sj, src in con.execute("SELECT basho_id, rikishi_id, shikona_jp, source FROM rikishi_basho_shikona")}
            self.assertEqual(got[("202507", 1)], ("豊昇龍", "hositori"))
            self.assertEqual(got[("202507", 3)], ("琴櫻", "hositori"))
            self.assertEqual(got[("202507", 4)], ("錦木", "hositori"))        # 十両もシコ名が付く
            self.assertEqual(got[("202509", 4)], ("錦木", "neighbour"))
            self.assertEqual(got[("202505", 4)], ("錦木", "neighbour"))
            self.assertEqual(got[("202509", 5)], ("新名", "master"))
            self.assertEqual(got[("202509", 6)], (None, "romaji"))


class CorrectionsAndAbsencesTest(unittest.TestCase):
    def _con(self):
        con = sqlite3.connect(":memory:")
        con.executescript("""
        CREATE TABLE banzuke (basho_id, rikishi_id, division, wins, losses, absences, wins_api, losses_api, absences_api,
            draws DEFAULT 0, retired_in_basho DEFAULT 0, retired_days);
        CREATE TABLE bout (basho_id, day, rikishi_id, result, is_playoff DEFAULT 0);
        CREATE TABLE rikishi (rikishi_id, intai);
        CREATE TABLE basho (basho_id, end_date);
        CREATE TABLE corrections (basho_id, rikishi_id, field, api_value, corrected_value, source, note);
        """)
        for b in ("202401", "202403"):
            con.execute("INSERT INTO basho VALUES (?, ?)", (b, b[:4] + "-" + b[4:] + "-25"))
        return con

    def test_apply_corrections_checks_api_value(self):
        con = self._con()
        con.execute("INSERT INTO banzuke VALUES ('202401',1,'Juryo',7,7,0,7,7,0,0,0,NULL)")
        row = {"basho_id": "202401", "rikishi_id": "1", "field": "wins", "api_value": "7", "corrected_value": "8",
               "source": "s", "note": "n"}
        apply_corrections(con, [row], log=lambda *_: None)
        self.assertEqual(con.execute("select wins, wins_api from banzuke").fetchone(), (8, 7))
        bad = dict(row, api_value="5")
        with self.assertRaises(RuntimeError):
            apply_corrections(con, [bad], log=lambda *_: None)

    def test_absences_rules(self):
        con = self._con()
        # 1: 休場込みで日数不足 (最後の登場ではない) -> 15-W-L
        con.execute("INSERT INTO banzuke VALUES ('202401',1,'Makuuchi',0,3,10,0,3,10,0,0,NULL)")
        con.execute("INSERT INTO banzuke VALUES ('202403',1,'Makuuchi',8,7,0,8,7,0,0,0,NULL)")
        # 2: 引分あり (W+L=14) -> 引分は休場にしない
        con.execute("INSERT INTO banzuke VALUES ('202401',2,'Juryo',8,6,0,8,6,0,0,0,NULL)")
        con.execute("INSERT INTO bout VALUES ('202401',7,2,'draw',0)")
        con.execute("INSERT INTO banzuke VALUES ('202403',2,'Juryo',8,7,0,8,7,0,0,0,NULL)")
        # 3: 最後の登場 + 引退日が場所終了以前 + 日数不足 -> 引退 (absences は API 値のまま)
        con.execute("INSERT INTO banzuke VALUES ('202401',3,'Makuuchi',3,8,0,3,8,0,0,0,NULL)")
        con.execute("INSERT INTO rikishi VALUES (3, '2024-01-20')")
        # 4: 最後の登場だが引退日が無い -> 引退とはみなさず 15-W-L
        con.execute("INSERT INTO banzuke VALUES ('202401',4,'Makuuchi',0,0,0,0,0,0,0,0,NULL)")
        # 5: 下位階級は対象外
        con.execute("INSERT INTO banzuke VALUES ('202401',5,'Makushita',3,3,1,3,3,1,0,0,NULL)")
        fix_sekitori_absences(con, log=lambda *_: None)
        q = lambda r, b="202401": con.execute(
            "select absences, absences_api, retired_in_basho, retired_days, draws from banzuke where rikishi_id=? and basho_id=?",
            (r, b)).fetchone()
        self.assertEqual(q(1), (12, 10, 0, None, 0))
        self.assertEqual(q(2), (0, 0, 0, None, 1))
        self.assertEqual(q(3), (0, 0, 1, 4, 0))
        self.assertEqual(q(4), (15, 0, 0, None, 0))
        self.assertEqual(q(5), (1, 1, 0, None, 0))


if __name__ == "__main__":
    unittest.main()


class ShikonaOverrideTest(unittest.TestCase):
    """apply_shikona_overrides: 期間内のその力士の全番付行 (段を問わない) を manual で上書き・追加する。"""

    def test_override(self):
        from prepare_data.enrich import SCHEMA_EXTRA, apply_shikona_overrides
        con = sqlite3.connect(":memory:")
        con.executescript("CREATE TABLE banzuke (basho_id, rikishi_id, division);" + SCHEMA_EXTRA)
        con.executemany("INSERT INTO banzuke VALUES (?,?,?)",
                        [("197009", 7, "Sandanme"), ("197011", 7, "Makushita"), ("197105", 7, "Makushita"), ("197011", 8, "Juryo")])
        con.execute("INSERT INTO rikishi_basho_shikona VALUES ('197011', 7, 'Makushita', '高ノ峰', 'hositori')")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "o.csv"
            p.write_text("rikishi_id,from_basho,to_basho,shikona_jp,source,note\n7,196605,197103,若三国,x,y\n", encoding="utf-8")
            apply_shikona_overrides(con, p, log=lambda *_: None)
        self.assertEqual(con.execute("SELECT basho_id, division, shikona_jp, source FROM rikishi_basho_shikona ORDER BY 1").fetchall(),
                         [("197009", "Sandanme", "若三国", "manual"), ("197011", "Makushita", "若三国", "manual")])
