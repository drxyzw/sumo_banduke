"""banzuke_model のテスト (pandas が無い環境ではスキップ)。backend/.venv/bin/python -m unittest で実行する。"""

import unittest

try:
    import numpy as np
    import pandas as pd
    from banzuke_model.assign import assign_to_slots, order_continuing
    from banzuke_model.metrics import kappa_unweighted, lwk_scores, movement_categories, qwk_scores
    from banzuke_model.evaluate import slot_keys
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
    def test_kadoban_rule_by_era(self):
        # 1969-07 以降は2場所連続 (kadoban)、それ以前は3場所連続 (kadoban2) の失敗で陥落
        df = pd.DataFrame({"basho_id": ["196905", "196905", "196907", "196907", "202001"], "class_idx": [1, 1, 1, 1, 1],
                           "kadoban": [1, 1, 1, 0, 0], "kadoban2": [0, 1, 0, 0, 0], "o_fail_now": [1, 1, 1, 1, 1]})
        self.assertEqual(rule_ozeki_demoted(df).tolist(), [False, True, True, False, False])

    def test_special_return_to_ozeki(self):
        df = pd.DataFrame({"basho_id": ["200001", "200001", "196905", "200001"], "class_idx": [2, 2, 2, 3], "p1_class_idx": [1, 1, 1, 1],
                           "wins": [10, 9, 10, 11], "sanyaku_n3": [1, 1, 1, 1], "sanyaku_w3": [10, 9, 10, 11]})
        # 1行目: 陥落翌場所に10勝 → 復帰。2行目: 9勝で不可。3行目: 制度前。4行目: 小結(関脇でない)は特例の対象外
        self.assertEqual(rule_promote_ozeki(df).tolist(), [True, False, False, False])


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class MetricTest(unittest.TestCase):
    def test_qwk_matches_sklearn_and_basic_properties(self):
        from sklearn.metrics import cohen_kappa_score
        rng = np.random.RandomState(0)
        a = rng.randint(0, 12, 300)
        p = np.clip(a + rng.randint(-2, 3, 300), 0, 11)
        labels = list(range(12))
        self.assertAlmostEqual(qwk_scores(a, p), cohen_kappa_score(a, p, weights="quadratic", labels=labels), places=10)
        self.assertAlmostEqual(lwk_scores(a, p), cohen_kappa_score(a, p, weights="linear", labels=labels), places=10)
        self.assertAlmostEqual(qwk_scores(a, a), 1.0)
        self.assertTrue(np.isnan(qwk_scores([3, 3, 3], [3, 3, 3])))       # 全員同じカテゴリなら定義できない
        self.assertLess(qwk_scores(a, a[::-1]), qwk_scores(a, p))          # でたらめ寄りほど低い

    def test_single_row_group_is_nan(self):
        self.assertTrue(np.isnan(qwk_scores([3], [5])))
        self.assertTrue(np.isnan(lwk_scores([3], [5])))

    def test_unweighted_kappa(self):
        self.assertAlmostEqual(kappa_unweighted(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertAlmostEqual(kappa_unweighted(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)

    def test_slot_keys_distinguish_side_and_haridashi(self):
        slots = pd.DataFrame({"class_idx": [0, 0, 0, 4, 4], "rank_number": [1, 1, 2, 3, 3],
                              "side": ["East", "West", "East", "East", "West"]})
        k = slot_keys(slots)
        self.assertEqual(k.cat_level.tolist(), [0, 1, 2, 3, 4])   # 横綱1東 / 横綱1西 / 横綱2東(張出) / 前頭3東 / 前頭3西 は別の位置
        self.assertTrue(k.key.is_monotonic_increasing)

    def test_movement_direction_with_side(self):
        res = pd.DataFrame({"division": ["Makuuchi"] * 3, "n_division": ["Makuuchi", "Juryo", "Makuuchi"],
                            "pred_division": ["Makuuchi"] * 3,
                            "t_key": [4 * 10000 + 3 * 2, 4 * 10000 + 3 * 2, 4 * 10000 + 3 * 2 + 1],
                            "act_key": [4 * 10000 + 3 * 2 + 1, 5 * 10000 + 2, 4 * 10000 + 3 * 2 + 1],
                            "pred_key": [4 * 10000 + 3 * 2, 4 * 10000 + 3 * 2 + 1, 4 * 10000 + 2 * 2],
                            "n_rank_name": ["Maegashira", "Juryo", "Maegashira"], "pred_rank_name": ["Maegashira"] * 3})
        m = movement_categories(res)
        self.assertEqual(m.dir_act.tolist(), ["down", "down", "same"])     # M3東 -> M3西 は「下」、同じ枚数・東西は「同じ」
        self.assertEqual(m.dir_pred.tolist(), ["same", "down", "up"])
        self.assertEqual(m.div_act.tolist(), ["same", "demoted", "same"])
        self.assertEqual(m.st_act.tolist(), ["M", "J", "M"])


if __name__ == "__main__":
    unittest.main()
