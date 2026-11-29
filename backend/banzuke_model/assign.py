"""予測した位置から、次場所の番付 (スロット構造) へ割り当てる。

Phase 1 ではスロット構造はオラクル: 実際の次場所の番付の (階級, 枚数, 東西) の並びをそのまま使い、
予測順に埋める。次場所で新規・復帰などの理由で「t に載っていない」力士が占めるスロットは飛ばす
(それらの力士の位置は予測対象外なので、これもオラクル)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def order_continuing(cont: pd.DataFrame, score: np.ndarray, group: np.ndarray | None = None) -> np.ndarray:
    """予測順 (上位から) の行位置の並びを返す。

    score が大きいほど上位 (位置は 0 に近いほど大きい)。group があれば小さい値を先に (0=横綱群, 1=大関群, 2=その他)。
    同点は 場所 t の位置 (pos_c) が上の者、次に番付順が上の者を先にする。
    """
    g = np.zeros(len(cont)) if group is None else group
    keys = np.lexsort((cont["banzuke_order"].to_numpy(), -cont["pos_c"].to_numpy(), -np.asarray(score), g))
    return keys


def assign_to_slots(cont: pd.DataFrame, slots: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    """cont: 次場所にも載る力士 (行)、slots: 次場所の全スロット (banzuke_order 昇順の行)。

    戻り値: cont の各行について pred_slot_order (割り当てたスロットの banzuke_order) と pred_idx (予測順位) などを持つ。
    """
    cont_ids = set(cont["rikishi_id"])
    avail = slots[slots["rikishi_id"].isin(cont_ids)].sort_values("banzuke_order")
    assert len(avail) == len(cont), (len(avail), len(cont))
    out = cont.iloc[order].copy()
    out["pred_idx"] = np.arange(len(out))
    out["pred_slot_order"] = avail["banzuke_order"].to_numpy()
    out["pred_rank_name"] = avail["rank_name"].to_numpy()
    out["pred_rank_number"] = avail["rank_number"].to_numpy()
    out["pred_side"] = avail["side"].to_numpy()
    out["pred_division"] = avail["division"].to_numpy()
    out["pred_model_div"] = avail["model_div"].to_numpy()
    for c in ("cat_level", "key"):          # κ 指標用: 半枚単位のスロット位置 (階級, 枚数, 東西) の通し番号と並べ替えキー
        if c in avail:
            out[f"pred_{c}"] = avail[c].to_numpy()
    # 実際の順位 (継続力士の中での順序)
    act = out["n_banzuke_order"].rank(method="first").astype(int) - 1
    out["act_idx"] = act.to_numpy()
    return out
