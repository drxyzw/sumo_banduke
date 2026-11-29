import datetime as dt
import unittest

from sumo_data.build import is_tsukedashi, parse_rank
from sumo_data.fetch import basho_ids, is_final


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

    def test_basho_ids(self):
        self.assertEqual(basho_ids("202409", "202503"), ["202409", "202411", "202501", "202503"])


if __name__ == "__main__":
    unittest.main()
