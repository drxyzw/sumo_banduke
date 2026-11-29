"""番付上の位置を数値化する3つの尺度 (model.md の「序列付け」に基づく)。

どの尺度も「上位から 0.5 ずつ下がる」: 東の枚数 k (0始まり) は -k、西は -k-0.5。
枚数 (レベル) は (階級, 枚数) の組で、その番付に実在するものを上から数える
(張出の有無で後続の値が変わる。model.md の例どおり)。

a) モデル区分内の尺度 (`pos_a`): Y, O, SKM(関脇・小結・前頭), J, Ms, Sd, Jd, Jk それぞれの先頭が 0。
b) 番付全体の尺度 (`pos_b`): 番付全体の先頭が 0。区分をまたぐ移動の d が定義できる。
c) 固定ラベル尺度 (`pos_c`): 構造 (三役の人数・張出の有無) に依存せず、ラベルだけで決まる値。
   前頭1枚目東は常に同じ値になるので、構造の変化が d に漏れない。
"""

from __future__ import annotations

import pandas as pd

MODEL_DIVISIONS = ["Y", "O", "SKM", "J", "Ms", "Sd", "Jd", "Jk"]
DIVISIONS = ["Makuuchi", "Juryo", "Makushita", "Sandanme", "Jonidan", "Jonokuchi"]
CLASS_ORDER = ["Yokozuna", "Ozeki", "Sekiwake", "Komusubi", "Maegashira", "Juryo", "Makushita",
               "Sandanme", "Jonidan", "Jonokuchi"]
CLASS_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
MODEL_DIV_OF_CLASS = {"Yokozuna": "Y", "Ozeki": "O", "Sekiwake": "SKM", "Komusubi": "SKM",
                      "Maegashira": "SKM", "Juryo": "J", "Makushita": "Ms", "Sandanme": "Sd",
                      "Jonidan": "Jd", "Jonokuchi": "Jk"}

# 固定ラベル尺度のレベル基準 (階級ごとの先頭レベル)。最大枚数に十分な余裕を持たせた定数。
# 実データの最大: 横綱2 大関3 関脇3 小結2 前頭22 十両24 幕下101 三段目120 序二段210 序ノ口77
FIXED_BASE = {"Yokozuna": 0, "Ozeki": 2, "Sekiwake": 5, "Komusubi": 8, "Maegashira": 10,
              "Juryo": 33, "Makushita": 58, "Sandanme": 160, "Jonidan": 281, "Jonokuchi": 493}


def add_positions(bz: pd.DataFrame) -> pd.DataFrame:
    """banzuke の DataFrame (全場所) に class_idx, model_div, pos_a, pos_b, pos_c を追加して返す。

    必要な列: basho_id, rank_name, rank_number, side。rank_number が NaN の行は 1 とみなす。
    """
    bz = bz.copy()
    bz["rank_number"] = bz["rank_number"].fillna(1).astype(int)
    bz["class_idx"] = bz["rank_name"].map(CLASS_IDX)
    bz["model_div"] = bz["rank_name"].map(MODEL_DIV_OF_CLASS)
    west = (bz["side"] == "West").astype(float) * 0.5
    key = bz["class_idx"] * 1000 + bz["rank_number"]            # (階級, 枚数) の組を1つの数にする
    # レベル = その番付 (グループ) に実在する (階級, 枚数) を上から数えた 0 始まりの番号
    lv_b = key.groupby(bz["basho_id"]).rank(method="dense") - 1
    lv_a = key.groupby([bz["basho_id"], bz["model_div"]]).rank(method="dense") - 1
    bz["pos_b"] = -lv_b - west
    bz["pos_a"] = -lv_a - west
    # 固定ラベル: 階級の基準 + (枚数-1)。Jonokuchi の枚数0 (196511) は 0 のまま (基準-1にはならないよう max)
    base = bz["rank_name"].map(FIXED_BASE)
    bz["pos_c"] = -(base + (bz["rank_number"] - 1).clip(lower=0)) - west
    return bz


def slot_ordinal(bz: pd.DataFrame) -> pd.Series:
    """場所内の通し順 (1始まり)。banzuke_order をそのまま使う。"""
    return bz["banzuke_order"]
