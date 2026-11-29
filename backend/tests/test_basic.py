import datetime as dt
import sqlite3
import tempfile
import unittest
from pathlib import Path

from sumo_data.build import is_tsukedashi, parse_rank
from sumo_data.build import build
from sumo_data.fetch import DIVISIONS, _write_json, basho_ids, is_final, next_basho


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
        build(raw, self.db, log=lambda *_: None)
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
            build(raw, db, log=lambda *_: None)
            con = sqlite3.connect(db)
            q = lambda sql: con.execute(sql).fetchall()
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={A}"), [(Y,)])  # 触らない
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={Y}"), [(A,)])  # 幽霊 -> A
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={X}"), [(B,)])  # A のID -> B
            self.assertEqual(q(f"select opponent_id from bout where rikishi_id={B}"), [(X,)])
            con.close()


if __name__ == "__main__":
    unittest.main()
