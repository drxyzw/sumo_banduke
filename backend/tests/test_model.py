"""banzuke_model のテスト (pandas が無い環境ではスキップ)。backend/.venv/bin/python -m unittest で実行する。"""

import unittest

try:
    import numpy as np
    import pandas as pd
    from banzuke_model.assign import assign_to_slots, order_continuing
    from banzuke_model.positions import add_positions
    from banzuke_model.status import rule_ozeki_demoted, rule_promote_ozeki
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def _bz(rows, basho="202001"):
    """rows: (rank_name, rank_number, side) のリスト -> 位置付きの DataFrame"""
    df = pd.DataFrame(rows, columns=["rank_name", "rank_number", "side"])
    df["basho_id"] = basho
    return add_positions(df)


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class PositionTest(unittest.TestCase):
    def test_no_haridashi(self):
        bz = _bz([("Sekiwake", 1, "East"), ("Sekiwake", 1, "West"), ("Komusubi", 1, "East"), ("Komusubi", 1, "West"),
                  ("Maegashira", 1, "East"), ("Maegashira", 1, "West"), ("Maegashira", 2, "East")])
        self.assertEqual(bz.pos_a.tolist(), [0, -0.5, -1, -1.5, -2, -2.5, -3])  # model.md の「張出がいなければ」の例

    def test_with_haridashi(self):
        bz = _bz([("Sekiwake", 1, "East"), ("Sekiwake", 1, "West"), ("Sekiwake", 2, "East"), ("Sekiwake", 2, "West"),
                  ("Komusubi", 1, "East"), ("Komusubi", 1, "West"), ("Komusubi", 2, "East"),
                  ("Maegashira", 1, "East"), ("Maegashira", 1, "West")])
        # 張出あり: 東小結筆頭 = -2、東前頭筆頭 = -4 (小結2枚目の東が -3、西は無いので次の枚数が -4)
        self.assertEqual(bz.pos_a.tolist(), [0, -0.5, -1, -1.5, -2, -2.5, -3, -4, -4.5])

    def test_yokozuna_ozeki_groups(self):
        bz = _bz([("Yokozuna", 1, "East"), ("Yokozuna", 1, "West"), ("Yokozuna", 2, "East"), ("Yokozuna", 2, "West"),
                  ("Ozeki", 1, "East"), ("Ozeki", 1, "West"), ("Ozeki", 2, "East")])
        self.assertEqual(bz.pos_a.tolist(), [0, -0.5, -1, -1.5, 0, -0.5, -1])  # model.md の横綱・大関の例
        self.assertEqual(bz.pos_b.tolist(), [0, -0.5, -1, -1.5, -2, -2.5, -3])  # 番付全体では連続

    def test_fixed_label_independent_of_structure(self):
        a = _bz([("Sekiwake", 1, "East"), ("Komusubi", 1, "East"), ("Maegashira", 1, "East")])
        b = _bz([("Sekiwake", 1, "East"), ("Sekiwake", 2, "East"), ("Komusubi", 1, "East"), ("Komusubi", 2, "East"),
                 ("Maegashira", 1, "East")])
        self.assertEqual(a.pos_c.iloc[-1], b.pos_c.iloc[-1])       # 前頭筆頭東は構造によらず同じ
        self.assertNotEqual(a.pos_a.iloc[-1], b.pos_a.iloc[-1])    # モデル区分内の尺度は構造で変わる

    def test_lower_division_and_cross_division(self):
        bz = _bz([("Maegashira", 16, "West"), ("Juryo", 1, "East"), ("Juryo", 1, "West"), ("Makushita", 1, "East")])
        self.assertEqual(bz.pos_a.tolist(), [-0.5, 0.0, -0.5, 0.0])
        self.assertEqual(bz.pos_b.tolist(), [-0.5, -1.0, -1.5, -2.0])   # 区分をまたいでも連続
        self.assertTrue(bz.pos_c.is_monotonic_decreasing)


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class AssignTest(unittest.TestCase):
    def test_skip_non_continuing_slots_and_order(self):
        slots = pd.DataFrame({"rikishi_id": [10, 11, 12, 13], "banzuke_order": [1, 2, 3, 4],
                              "rank_name": ["Maegashira"] * 4, "rank_number": [1, 1, 2, 2],
                              "side": ["East", "West", "East", "West"], "division": ["Makuuchi"] * 4, "model_div": ["SKM"] * 4})
        cont = pd.DataFrame({"rikishi_id": [10, 12, 13], "banzuke_order": [1, 2, 3], "pos_c": [-10, -10.5, -11],
                             "n_banzuke_order": [1, 3, 4]})  # 11 は次場所に新規で入った別の力士のスロット (id 11 は cont に居ない)
        order = order_continuing(cont, score=np.array([-12.0, -10.0, -11.0]))   # 12 が最上位予想、次に 13、最後に 10
        res = assign_to_slots(cont, slots, order)
        got = dict(zip(res.rikishi_id, res.pred_slot_order))
        self.assertEqual(got, {12: 1, 13: 3, 10: 4})           # スロット 2 (非継続者) は飛ばす
        self.assertEqual(dict(zip(res.rikishi_id, res.act_idx)), {10: 0, 12: 1, 13: 2})

    def test_tie_break_uses_previous_position(self):
        cont = pd.DataFrame({"rikishi_id": [1, 2], "banzuke_order": [2, 1], "pos_c": [-5.0, -3.0]})
        order = order_continuing(cont, score=np.array([-4.0, -4.0]))
        self.assertEqual(order.tolist(), [1, 0])               # 同点なら前場所の位置が上 (pos_c が大きい) の 2 が先

    def test_group_priority(self):
        cont = pd.DataFrame({"rikishi_id": [1, 2, 3], "banzuke_order": [1, 2, 3], "pos_c": [0.0, -2.0, -5.0]})
        order = order_continuing(cont, score=np.array([-100.0, -1.0, -2.0]), group=np.array([0, 2, 1]))
        self.assertEqual(order.tolist(), [0, 2, 1])            # 横綱群 -> 大関群 -> その他


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class StatusRuleTest(unittest.TestCase):
    def test_kadoban_only_since_1969_07(self):
        df = pd.DataFrame({"basho_id": ["196905", "196907", "202001"], "class_idx": [1, 1, 1], "kadoban": [1, 1, 0],
                           "o_fail_now": [1, 1, 1]})
        self.assertEqual(rule_ozeki_demoted(df).tolist(), [False, True, False])

    def test_special_return_to_ozeki(self):
        df = pd.DataFrame({"basho_id": ["200001", "200001", "196905", "200001"], "class_idx": [2, 2, 2, 3], "p1_class_idx": [1, 1, 1, 1],
                           "wins": [10, 9, 10, 11], "sanyaku_n3": [1, 1, 1, 1], "sanyaku_w3": [10, 9, 10, 11]})
        # 1行目: 陥落翌場所に10勝 → 復帰。2行目: 9勝で不可。3行目: 制度前。4行目: 小結(関脇でない)は特例の対象外
        self.assertEqual(rule_promote_ozeki(df).tolist(), [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
