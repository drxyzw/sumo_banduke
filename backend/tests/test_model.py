"""banzuke_model のテスト (pandas が無い環境ではスキップ)。backend/.venv/bin/python -m unittest で実行する。"""

import unittest

try:
    import numpy as np
    import pandas as pd
    from banzuke_model.assign import assign_to_slots, order_continuing
    from banzuke_model.metrics import kappa_unweighted, lwk_scores, movement_categories, qwk_scores
    from banzuke_model.evaluate import slot_keys
    from banzuke_model.positions import add_positions
    from banzuke_model.status import rule_ozeki_demoted, rule_promote_ozeki, yo_order, yo_rank_score
    from banzuke_model.dataset import add_covid_hold, add_hold_aware_ozeki
    from banzuke_model.assign import pin_slots
    from banzuke_model.structure import (build_structure, entrants_of, jonokuchi_size, predict_dropoff, quota, sanyaku_counts, sanyaku_rule_choose,
                                         side_seq)
    from banzuke_model.evaluate import summarize
    from banzuke_model.assign import assign_to_structure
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
class YoOrderTest(unittest.TestCase):
    """横綱・大関どうしの序列 (status.yo_order)。引数は wins, yusho, full_kyujo, pos (大きいほど上位), 対象場所。"""

    def test_full_absence_below_zero_win_appearance(self):
        # 0-5-10 (出場) は全休より上。前場所の位置は全休の方が上でも逆転しない。
        for tb in ("201901", "199001"):
            o = yo_order([0, 0, 0], [0, 0, 0], [1, 0, 1], [30, 10, 20], tb)
            self.assertEqual(list(o), [1, 0, 2], tb)

    def test_wins_first_then_previous_position(self):
        # 1-3-11 の上位者は 1-4-10 の下位者の上に残る (出場した負けどうしは勝ち星、同数なら位置)
        o = yo_order([1, 1, 5], [0, 0, 0], [0, 0, 0], [20, 10, 5], "201901")
        self.assertEqual(list(o), [2, 0, 1])
        o = yo_order([1, 1], [0, 0], [0, 0], [10, 20], "201901")
        self.assertEqual(list(o), [1, 0])

    def test_yusho_tie_only_from_2000(self):
        args = ([12, 12], [0, 1], [0, 0], [20, 10])
        self.assertEqual(list(yo_order(*args, "199911")), [0, 1])     # 1999年: 優勝は見ない -> 位置順
        self.assertEqual(list(yo_order(*args, "200001")), [1, 0])     # 2000年〜: 優勝者が上
        # 優勝しても勝ち星が少なければ上にならない
        self.assertEqual(list(yo_order([13, 12], [0, 1], [0, 0], [10, 20], "200101")), [0, 1])

    def test_new_yokozuna_last_only_from_2000(self):
        new = [True, False, False]
        args = ([14, 10, 9], [1, 0, 0], [0, 0, 0], [5, 30, 20])
        self.assertEqual(list(yo_order(*args, "200301", new)), [1, 2, 0])
        self.assertEqual(list(yo_order(*args, "199701", new)), [0, 1, 2])

    def test_rank_score_unique_and_target_from_argument(self):
        df = pd.DataFrame({"wins": [0, 0, np.nan], "yusho": [0, 0, np.nan], "full_kyujo": [1, 0, 1],
                           "pos_c": [9, 1, 5], "class_idx": [0, 0, 0], "n_basho_id": [np.nan] * 3})   # ghost のように行の n_ 列は NaN
        sc = yo_rank_score(df, "201901", "pos_c")
        self.assertEqual(list(np.argsort(-sc)), [1, 0, 2])
        self.assertEqual(len(set(sc)), 3)


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class CovidHoldTest(unittest.TestCase):
    """新型コロナ関連の休場の据え置き (dataset.add_covid_hold / add_hold_aware_ozeki / assign.pin_slots)。"""

    @staticmethod
    def _hold(rows, covid_ids, early=None):
        """rows: (rikishi_id, is_sekitori, wins, losses, fusen_loss)。fusen_loss は休場開始日 (7日目) 以降の不戦敗の数。
        covid_ids: csv に載っている力士。early: {力士: 休場開始日より前 (2日目) の不戦敗の数 (別の理由の欠場)}。"""
        import sqlite3, tempfile, os
        from pathlib import Path
        d = tempfile.mkdtemp()
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE bout (basho_id, rikishi_id, day, result, fusen)")
        for r in rows:
            for k in range(r[4]):
                con.execute("INSERT INTO bout VALUES ('202207', ?, ?, 'loss', 1)", (r[0], 7 + k))
            for k in range((early or {}).get(r[0], 0)):
                con.execute("INSERT INTO bout VALUES ('202207', ?, ?, 'loss', 1)", (r[0], 2 + k))
        bz = pd.DataFrame(rows, columns=["rikishi_id", "is_sekitori", "wins", "losses", "fusen_loss0"])
        bz["basho_id"] = "202207"
        csv = Path(d) / "c.csv"
        pd.DataFrame({"basho_id": ["202207"] * len(covid_ids), "rikishi_id": covid_ids, "start_day": [7] * len(covid_ids)}).to_csv(csv, index=False)
        out = add_covid_hold(bz.drop(columns="fusen_loss0"), con, csv)
        return dict(zip(out.rikishi_id, out.covid_hold))

    def test_undecided_vs_decided_and_default_loss(self):
        h = self._hold([(1, 1, 2, 5, 1),     # 2-4 + 不戦敗1 = 2-5 → 据え置き
                        (2, 1, 3, 10, 1),    # 不戦敗を除いても 9 敗 = 負け越し決定 → 通常
                        (3, 1, 8, 5, 1),     # 勝ち越し決定 → 通常
                        (4, 1, 7, 8, 0),     # 負け越し決定 (不戦敗なし) → 通常
                        (5, 0, 1, 5, 1),     # 幕下以下: 1-4 + 不戦敗 → 負けは不戦敗を除いて 4 → 負け越し決定 → 通常
                        (6, 0, 2, 3, 1),     # 幕下以下: 2-2 + 不戦敗 → 据え置き
                        (7, 1, 2, 5, 1)], [1, 2, 3, 4, 5, 6])   # 7 は csv に無い (コロナ以外の休場) → 通常
        self.assertEqual(h, {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1, 7: 0})

    def test_only_default_loss_after_withdrawal_is_excluded(self):
        # 大網のように、休場前 (2日目) にも不戦敗がある力士。休場に伴う不戦敗 (7日目以降) だけを引く。
        # 2-9 のうち 休場後の不戦敗は1 → 8敗 = 負け越し決定 → 据え置かない (全部の不戦敗を引くと 7 敗で誤って据え置く)
        self.assertEqual(self._hold([(8, 1, 2, 9, 1)], [8], early={8: 1}), {8: 0})
        self.assertEqual(self._hold([(8, 1, 2, 9, 2)], [8]), {8: 1})        # 不戦敗が2つとも休場後なら 7 敗 → 据え置き

    def test_pre_existing_absentee_not_in_csv_is_not_held(self):
        # 休場前から別の理由で休んでいた力士は csv に入れない (入れなければ据え置かれない)
        self.assertEqual(self._hold([(1, 1, 0, 0, 0)], []), {1: 0})
        self.assertEqual(self._hold([(1, 1, 0, 0, 0)], [1]), {1: 1})       # 初日から部屋ごと全休は据え置き

    def test_ozeki_kadoban_carry_over_mitakeumi(self):
        # 202205 6-9 (角番に) → 202207 据え置き (2-5, 不戦敗1) → 202209 4-11 → 陥落。202207 は失敗に数えず、角番の状態を引き継ぐ。
        bz = pd.DataFrame({"rikishi_id": [26] * 4, "bidx": [0, 1, 2, 3], "basho_id": ["202203", "202205", "202207", "202209"],
                           "class_idx": [1] * 4, "p1_class_idx": [np.nan, 1, 1, 1], "p1_wins": [np.nan, 11, 6, 2],
                           "p1_full_kyujo": [0] * 4, "kosho_ozeki_era": [0] * 4, "wins": [11, 6, 2, 4], "full_kyujo": [0] * 4,
                           "covid_hold": [0, 0, 1, 0]})
        bz["o_fail_now"] = (bz.wins < 8).astype(int)
        bz["kadoban"] = ((bz.p1_wins < 8)).astype(int)
        r = add_hold_aware_ozeki(bz)
        self.assertEqual(r.o_fail_now_h.tolist(), [0, 1, 0, 1])
        self.assertEqual(r.kadoban_h.tolist(), [0, 0, 1, 1])               # 202209 は据え置いた 202207 の角番を引き継ぐ (従来の kadoban も 1)
        self.assertEqual(r.kadoban.tolist(), [0, 0, 1, 1])
        r["kadoban2"] = 0
        r["basho_id"] = ["202203", "202205", "202207", "202209"]
        self.assertEqual(rule_ozeki_demoted(r).tolist(), [False, False, False, True])     # 202207 は陥落しない、202209 は陥落
        # 据え置きの場所が連続しても (ここでは 2場所) 引き継ぐ。据え置きの場所を挟んだ後に勝ち越したら角番は解ける
        bz2 = bz.copy(); bz2["covid_hold"] = [0, 0, 1, 1]; bz2["p1_wins"] = [np.nan, 11, 6, 2]
        self.assertEqual(add_hold_aware_ozeki(bz2).kadoban_h.tolist(), [0, 0, 1, 1])

    def test_pin_same_slot_conflict_and_missing_slot(self):
        avail = pd.DataFrame({"class_idx": [4] * 4, "rank_number": [1, 1, 2, 2], "side": ["East", "West", "East", "West"],
                              "division": ["Makuuchi"] * 4})
        cont = pd.DataFrame({"class_idx": [4, 4, 4, 4], "rank_number": [3, 3, 4, 20], "side": ["East", "West", "East", "East"],
                             "division": ["Makuuchi"] * 4})
        # 行0 (前頭3東) と行3 (前頭20東) が据え置き。前頭3東の枠は無いので最も近い空き枠 (前頭2西)、前頭20東は残りの一番近い枠 (前頭2東)。
        # 残り (行2, 行1) は予測順 [2, 1] で上から (前頭1東、前頭1西)
        s2r = pin_slots(cont, avail, np.array([3, 2, 1, 0]), np.array([True, False, False, True]))
        self.assertEqual(s2r.tolist(), [2, 1, 3, 0])
        # 同じ枠にいる据え置きの力士は同じ枠に置く。枠が (新しく載る力士などで) 埋まっていれば空いている枠に置き、残りの力士が上から埋める
        cont2 = pd.DataFrame({"class_idx": [4, 4], "rank_number": [1, 2], "side": ["East", "East"], "division": ["Makuuchi"] * 2})
        s2r = pin_slots(cont2, avail.iloc[[0, 2]].reset_index(drop=True), np.array([1, 0]), np.array([False, True]))
        self.assertEqual(s2r.tolist(), [0, 1])          # 行1 (前頭2東) は前頭2東の枠、行0 は残りの前頭1東
        avail_taken = avail.iloc[[1, 2]].reset_index(drop=True)   # 前頭1東の枠は他の力士で埋まっていて、空きは 1西 と 2東
        s2r = pin_slots(cont2, avail_taken, np.array([1, 0]), np.array([True, False]))
        self.assertEqual(s2r.tolist(), [0, 1])          # 行0 (前頭1東) は 1東が無いので最も近い 1西 に置く

    def test_pin_wrestler_without_own_slot_does_not_take_anothers_slot(self):
        # 前頭1東 (枠なし) と 前頭1西 (枠あり) が据え置き。前頭1東が近い枠の前頭1西を取ってしまわず、前頭1西は自分の枠に入る
        avail = pd.DataFrame({"class_idx": [4, 4], "rank_number": [1, 2], "side": ["West", "East"], "division": ["Makuuchi"] * 2})
        cont = pd.DataFrame({"class_idx": [4, 4], "rank_number": [1, 1], "side": ["East", "West"], "division": ["Makuuchi"] * 2})
        s2r = pin_slots(cont, avail, np.array([0, 1]), np.array([True, True]))
        self.assertEqual(s2r.tolist(), [1, 0])

    def test_covid_columns_are_not_model_features(self):
        import banzuke_model.models as M
        self.assertFalse({"covid_hold", "covid_abs", "covid_start", "fusen_loss", "o_fail_now_h", "kadoban_h"} & set(M.FEATURES))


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


def _cont(rows):
    """rows: (class_idx, wins, rank_number, division) -> 継続者の最小限の DataFrame"""
    d = pd.DataFrame(rows, columns=["class_idx", "wins", "rank_number", "division"])
    d["rikishi_id"] = range(1, len(d) + 1)
    d["n_banzuke_order"] = range(1, len(d) + 1)
    d["pos_c"] = 0.0
    d["banzuke_order"] = d["n_banzuke_order"]
    return d


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class StructureTest(unittest.TestCase):
    def test_side_order(self):
        self.assertEqual(side_seq(3), [(1, "East"), (1, "West"), (2, "East")])
        self.assertEqual(side_seq(0), [])

    def test_quota_by_era(self):
        self.assertEqual((quota("196603", "Makuuchi"), quota("196603", "Juryo"), quota("196603", "Makushita")), (40, 36, None))
        self.assertEqual((quota("196705", "Makuuchi"), quota("196705", "Makushita"), quota("196705", "Sandanme")), (34, 120, 200))
        self.assertEqual((quota("197011", "Makuuchi"), quota("197011", "Sandanme")), (34, 160))
        self.assertEqual((quota("197111", "Makuuchi"), quota("197201", "Makuuchi")), (34, 37))     # Wikipedia「番付」: 1972年1月から毎場所変動 (35〜37人)
        self.assertEqual((quota("197309", "Makuuchi"), quota("197907", "Makuuchi")), (36, 38))
        self.assertEqual(quota("199101", "Makuuchi"), 40)
        self.assertEqual((quota("200403", "Makuuchi"), quota("200403", "Juryo")), (42, 28))
        self.assertEqual(quota("202507", "Sandanme"), 160)

    def test_sanyaku_counts_rules(self):
        # 横綱1, 大関2(うち1人は陥落), 関脇2(勝ち越し), 小結2(1人勝ち越し)、前頭から大関昇進1
        rows = [(0, 12, 1, "Makuuchi"), (1, 10, 1, "Makuuchi"), (1, 5, 1, "Makuuchi"),
                (2, 9, 1, "Makuuchi"), (2, 8, 1, "Makuuchi"), (3, 9, 1, "Makuuchi"), (3, 6, 1, "Makuuchi"), (4, 13, 2, "Makuuchi")]
        c = _cont(rows)
        grp = np.array([0, 1, 2, 2, 2, 2, 2, 1])      # 前頭2枚目が大関群へ昇進、大関1人は陥落
        n = sanyaku_counts(c, grp, "rules")
        self.assertEqual((n["Yokozuna"], n["Ozeki"]), (1, 2))
        self.assertEqual(n["Sekiwake"], 3)            # 勝ち越し2 + 陥落1
        self.assertEqual(n["Komusubi"], 2)
        n0 = sanyaku_counts(c, np.full(len(c), 2), "none", ((99, 12, 4), "const2"))   # 地位ルール無し: 昇進・陥落は考えず、いまの人数
        self.assertEqual((n0["Yokozuna"], n0["Ozeki"], n0["Sekiwake"]), (1, 2, 3))   # 前頭2枚目の12勝以上が関脇の枠を押し上げる

    def _struct(self, basho="200501"):
        n_cont = 700
        cont = pd.DataFrame({"class_idx": [4] * n_cont, "wins": 7, "rank_number": 1, "division": "Sandanme"})
        cont["rikishi_id"] = range(1, n_cont + 1)
        ent = pd.DataFrame({"rikishi_id": [9001, 9002], "division": ["Jonokuchi", "Jonokuchi"], "banzuke_order": [9, 10],
                            "from_top": [0, 1], "from_bottom": [1, 0]})
        hist = pd.DataFrame({"jk": [], "rest": [], "ent": [], "start": []}, index=pd.Index([], dtype=str))
        return cont, build_structure(basho, {}, cont, np.full(n_cont, 2), "none", ent, hist), ent

    def test_build_structure_counts_and_order(self):
        cont, s, ent = self._struct()
        self.assertEqual(len(s), len(cont) + len(ent))                       # 枠の総数 = 継続者 + 新しく載る力士
        mk = s[s.division == "Makuuchi"]
        self.assertEqual(len(mk), 42)                                         # 2005年の幕内定員
        self.assertEqual(int((s.division == "Juryo").sum()), 28)
        self.assertEqual(int((s.division == "Makushita").sum()), 120)
        self.assertEqual(int((s.division == "Sandanme").sum()), 200)
        self.assertEqual(s.banzuke_order.tolist(), list(range(1, len(s) + 1)))
        m = s[s.rank_name == "Maegashira"]
        self.assertEqual((m.rank_number.iloc[0], m.side.iloc[0], m.side.iloc[1]), (1, "East", "West"))    # 東が先
        self.assertEqual(len(m), 42 - 2 - 2)                                  # 全員前頭の継続者なので 横綱・大関 0、関脇・小結 2+2
        # 新弟子は序ノ口の一番下に置かれる
        jk = s[s.division == "Jonokuchi"]
        self.assertEqual(jk.rikishi_id.iloc[-1], 9002)
        self.assertEqual(jk.rikishi_id.iloc[-2], 9001)

    def test_assign_skips_entrant_slots(self):
        cont, s, ent = self._struct()
        from banzuke_model.evaluate import slot_keys
        s = slot_keys(s)
        cont = cont.assign(n_banzuke_order=range(1, len(cont) + 1), pos_c=0.0)
        res = assign_to_structure(cont, s, np.arange(len(cont)))
        self.assertEqual(len(res), len(cont))
        self.assertFalse(set(res.pred_slot_order) & set(s[s.rikishi_id.notna()].banzuke_order))

    def test_jonokuchi_size_is_clipped(self):
        h = pd.DataFrame({"jk": [10] * 30, "rest": [100] * 30, "ent": [5] * 30, "start": [10] * 30}, index=[f"{1990 + i // 6}{(i % 6) * 2 + 1:02d}" for i in range(30)])
        v = jonokuchi_size(h, "199911", rest=50, ent=5, start=10)
        self.assertTrue(5 <= v <= 50)
        self.assertEqual(jonokuchi_size(h.iloc[:3], "199911", 100, 20, 40), 50)    # 履歴不足: 20 + 0.75*40


@unittest.skipUnless(HAVE, "pandas/numpy が必要")
class DropoffAndMetricTest(unittest.TestCase):
    def test_dropoff_rule_uses_only_past_and_excludes_announced(self):
        hist = pd.DataFrame({"basho_id": ["199001", "199003", "199005"], "key": ["Jonokuchi|0"] * 3, "n": [20, 20, 20], "k": [12, 12, 12]})
        rows = pd.DataFrame({"division": ["Jonokuchi", "Jonokuchi", "Sandanme"], "played": [0, 7, 0], "retire_known": [0, 0, 0]})
        self.assertEqual(predict_dropoff(rows, hist, "199007").tolist(), [True, False, False])      # 序ノ口で全休 → 転落と予想
        self.assertEqual(predict_dropoff(rows, hist, "199003").tolist(), [False, False, False])      # 過去の人数が足りない (1場所 20人 < 30)
        rows["retire_known"] = [1, 0, 0]
        self.assertEqual(predict_dropoff(rows, hist, "199007").tolist(), [False, False, False])      # 引退が公表済みの力士は別扱い

    def test_sanyaku_rule_choice_is_walk_forward(self):
        idx = [f"19{70 + i // 6:02d}{(i % 6) * 2 + 1:02d}" for i in range(40)]
        cols = {"s_kk": 0, "k_kk": 0, "dem": 0, "act_S": 2, "act_K": 2}
        h = pd.DataFrame([{**cols} for _ in idx], index=idx)
        for kt in (10, 11, 12):
            h[f"k{kt}"] = 0
        for mt in (11, 12, 13):
            for mr in (3, 4, 6):
                h[f"m{mt}_{mr}"] = 0
        self.assertEqual(sanyaku_rule_choose(h, "197001")[1], "const2")             # 履歴不足
        self.assertEqual(sanyaku_rule_choose(h, idx[-1])[1], "const2")
        h.loc[idx[30:], ["s_kk", "act_S"]] = [3, 3]                                  # 後半だけ 関脇が3枠になる場合: 前半だけ見て選ぶ時は影響しない
        sc_before, _ = sanyaku_rule_choose(h, idx[30])
        self.assertEqual(sc_before, (99, 99, 3))

    def test_exact_is_subset_of_within1(self):
        rng = np.random.RandomState(0)
        n = 500
        act = rng.randint(0, 50, n)
        r = pd.DataFrame({"n_basho_id": "200001", "model": "m", "status": "rules", "act_cat": act, "pred_cat_level": act + rng.randint(-3, 4, n),
                          "act_key": act * 2, "pred_key": act * 2 + 1, "pred_rank_name": "Maegashira", "n_rank_name": "Maegashira",
                          "pred_rank_number": 1, "n_rank_number": 1, "n_division": "Makuuchi", "n_model_div": "SKM"})
        s = summarize(r, ["model"]).iloc[0]
        self.assertLessEqual(s.exact_slot, s.within1)
        self.assertAlmostEqual(s.exact_slot, float((r.act_cat == r.pred_cat_level).mean()))
