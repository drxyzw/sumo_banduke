"""予測した順に、次場所の番付の枠へ割り当てる。

通常 (assign_to_structure) は、`structure.py` で場所 t までの情報から予想した枠の表に、予測順に埋める。
新しく載る力士 (新弟子・付出・再入門・復帰) の枠は予想した表の中でその力士が占めているので飛ばす。

参考用 (assign_to_slots) は、実際の次場所の枠の並び (横綱・大関・関脇・小結の枠の数、各段の人数) をそのまま使う。
これは次場所の番付を見ないと分からない情報を使うので、予想としては甘い評価 (参考の行としてだけ残す)。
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


def pin_slots(cont: pd.DataFrame, avail: pd.DataFrame, order: np.ndarray, pin: np.ndarray) -> np.ndarray:
    """空き枠 avail (banzuke_order 昇順) に入れる力士の行位置 slot_to_row を返す。

    pin (cont の各行が据え置き = 新型コロナ関連の休場で前場所と同じ地位・枚数・東西に置く力士か) の力士を先に、予想の枠の中の同じ (階級, 枚数, 東西) の
    空き枠に置く。その枠が無い (枠の数が足りない) か、すでに新しく載る力士が入っている場合は、同じ段の中でいちばん近い空き枠 (自分の枠が空いている力士を先に置くので、枠を奪われない)
    (階級・枚数・東西の並びの距離。同じなら上位の枠) に置く。残りの力士は order (予測順) で残りの枠を上から埋める。
    """
    n = len(cont)
    slot_to_row = np.full(n, -1)
    free = np.ones(n, bool)
    a_key = (avail["class_idx"] * 10000 + avail["rank_number"].fillna(1).astype(int) * 2 + (avail["side"] == "West").astype(int)).to_numpy()
    a_div = avail["division"].to_numpy()
    rows = np.flatnonzero(pin)
    c_key = (cont["class_idx"] * 10000 + cont["rank_number"].fillna(1).astype(int) * 2 + (cont["side"] == "West").astype(int)).to_numpy()
    order_rows = sorted(rows, key=lambda i: (c_key[i], i))
    # 1周目: 自分の枠 (同じ段・階級・枚数・東西) が空いている据え置きの力士を先にその枠に置く。
    # 2周目: 自分の枠が無い力士だけが、近い空き枠に入る (他の据え置きの力士の枠を奪わないため)
    done = set()
    for r in order_rows:
        own = np.flatnonzero(free & (a_div == cont["division"].iloc[r]) & (a_key == c_key[r]))
        if len(own):
            j = own[0]
            slot_to_row[j] = r
            free[j] = False
            done.add(r)
    for r in order_rows:
        if r in done:
            continue
        want = c_key[r]
        cand = np.flatnonzero(free & (a_div == cont["division"].iloc[r]))
        if not len(cand):
            cand = np.flatnonzero(free)
        j = cand[np.argmin(np.abs(a_key[cand] - want) * 1.0 + 1e-6 * cand)]      # 同じ距離なら上位 (番号の小さい枠)
        slot_to_row[j] = r
        free[j] = False
    pinned = set(rows.tolist())
    rest = [r for r in order if r not in pinned]
    slot_to_row[free] = rest
    return slot_to_row


def assign_to_structure(cont: pd.DataFrame, struct: pd.DataFrame, order: np.ndarray, pin: np.ndarray | None = None) -> pd.DataFrame:
    """予想した枠の表 struct (新しく載る力士の枠は rikishi_id が入っている) の空き枠を、予測順に上から埋める。

    cont には、番付外に転落したのに載ると予想した力士 (ghost) も入れてよい。戻り値に ghost_flag 列を付けるので、呼び出し側が評価の行から外す。
    戻り値の列は assign_to_slots と近い (pred_slot_order は予想した番付での通し番号)。pred_idx / act_idx は ghost を外した後で付け直す。
    """
    avail = struct[struct["rikishi_id"].isna()].sort_values("banzuke_order")
    assert len(avail) == len(cont), (len(avail), len(cont))
    if pin is not None and pin.any():
        order = pin_slots(cont, avail, order, pin)
    out = cont.iloc[order].copy()
    out["ghost_flag"] = out["n_banzuke_order"].isna().to_numpy()
    out["pred_idx"] = np.arange(len(out))
    out["pred_slot_order"] = avail["banzuke_order"].to_numpy()
    out["pred_rank_name"] = avail["rank_name"].to_numpy()
    out["pred_rank_number"] = avail["rank_number"].to_numpy()
    out["pred_side"] = avail["side"].to_numpy()
    out["pred_division"] = avail["division"].to_numpy()
    out["pred_model_div"] = avail["model_div"].to_numpy()
    for c in ("cat_level", "key"):
        out[f"pred_{c}"] = avail[c].to_numpy()
    out["act_idx"] = 0
    return out
