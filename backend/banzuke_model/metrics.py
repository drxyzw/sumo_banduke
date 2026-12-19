"""順位の一致度を『厳密なスロット一致』より緩く測る指標: 重み付き κ (QWK・線形重み) と、昇降の分類の κ。

順位の尺度 (cat_level) は、その場所の番付に実在する (階級, 枚数, 東西) を上から数えた半枚単位の通し番号。
M3東 と M3西 は別、横綱1東 と 横綱1西 も別、張出 (枚数2など) もそれぞれ別の位置。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DIV_IDX = {"Makuuchi": 0, "Juryo": 1, "Makushita": 2, "Sandanme": 3, "Jonidan": 4, "Jonokuchi": 5}
CLASS_NAME_IDX = {"Yokozuna": 0, "Ozeki": 1, "Sekiwake": 2, "Komusubi": 3, "Maegashira": 4, "Juryo": 5, "Makushita": 6,
                  "Sandanme": 7, "Jonidan": 8, "Jonokuchi": 9}


def qwk_scores(a, p) -> float:
    """整数スコア a (実際) と p (予測) の二次重み付き κ。

    sklearn の cohen_kappa_score(weights='quadratic') と一致するのは、sklearn に**全ラベル (labels=0..最大値)** を渡した場合のみ
    (ラベルを省略すると、データに現れたカテゴリだけで重みを作るので値が変わりうる)。
    重みが (i-j)^2 なので、混同行列を作らずに 1 - N*Σ(a-p)^2 / (N*Σa^2 + N*Σp^2 - 2*Σa*Σp) で計算できる。
    分母が 0 (全員が同じカテゴリ) や、1行しかないグループは NaN。
    """
    a = np.asarray(a, float)
    p = np.asarray(p, float)
    n = len(a)
    den = n * (a * a).sum() + n * (p * p).sum() - 2 * a.sum() * p.sum()
    if n < 2 or den <= 0:
        return float("nan")
    return float(1 - n * ((a - p) ** 2).sum() / den)


def _pair_abs_sum(a: np.ndarray, p: np.ndarray) -> float:
    ps = np.sort(p)
    cs = np.concatenate([[0.0], np.cumsum(ps)])
    idx = np.searchsorted(ps, a, side="left")
    below = a * idx - cs[idx]                      # p < a の項
    above = (cs[-1] - cs[idx]) - a * (len(ps) - idx)  # p >= a の項
    return float((below + above).sum())


def lwk_scores(a, p) -> float:
    """線形重み付き κ。sklearn の weights='linear' と一致するのは、全ラベル (labels=0..最大値) を渡した場合のみ。1行以下は NaN。"""
    a = np.asarray(a, float)
    p = np.asarray(p, float)
    n = len(a)
    if n < 2:
        return float("nan")
    den = _pair_abs_sum(a, p) / n
    return float(1 - np.abs(a - p).sum() / den) if den > 0 else float("nan")


def kappa_unweighted(y, p) -> float:
    y = np.asarray(y)
    p = np.asarray(p)
    if len(np.unique(np.concatenate([y, p]))) < 2:
        return float("nan")
    return float(cohen_kappa_score(y, p))


def decade_of(b: pd.Series) -> pd.Series:
    return (b.str[:4].astype(int) // 10 * 10).astype(str) + "s"


def weighted_kappa_tables(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """QWK / 線形重み κ。

    - whole: 番付全体 (全階級を1つの尺度に載せる)。場所ごとに計算して平均 (mean) と、場所ごとの値の標準偏差。
    - division: 実際の次場所の階級の力士だけを取り、階級内の相対位置 (階級の先頭スロット=0) で比べる。実際の位置は実際の番付の階級、
      予測の位置は予想した枠の表の同じ階級の中で数える。予測スロットがその階級の外にある場合は、予想した階級の範囲 [先頭, 末尾] にクリップする。
      場所ごとに計算して平均 (mean) と、全場所をまとめた pooled。
    """
    r = res.copy()
    r["decade"] = decade_of(r["n_basho_id"])
    keys = ["model", "status", "n_basho_id"]
    # 番付全体 (場所ごと)
    rows = []
    for k, g in r.groupby(keys):
        rows.append((*k, qwk_scores(g.act_cat, g.pred_cat_level), lwk_scores(g.act_cat, g.pred_cat_level)))
    whole = pd.DataFrame(rows, columns=keys + ["qwk", "lwk"])
    whole["decade"] = decade_of(whole["n_basho_id"])
    # 階級内 (実際の次場所の階級)
    r["a_rel"] = r.act_cat - r.act_dmin
    r["p_rel"] = r.pred_cat_level.clip(lower=r.pred_dmin, upper=r.pred_dmax) - r.pred_dmin
    rows = []
    for k, g in r.groupby(keys + ["n_division"]):
        rows.append((*k, qwk_scores(g.a_rel, g.p_rel), lwk_scores(g.a_rel, g.p_rel), len(g)))
    dv = pd.DataFrame(rows, columns=keys + ["division", "qwk", "lwk", "n"])
    dv["decade"] = decade_of(dv["n_basho_id"])
    out = {
        "whole_overall": whole.groupby(["model", "status"])[["qwk", "lwk"]].mean().reset_index(),
        "whole_decade": whole.groupby(["model", "status", "decade"])[["qwk", "lwk"]].mean().reset_index(),
        "division_mean": dv.groupby(["model", "status", "division"])[["qwk", "lwk"]].mean().reset_index(),
        "division_decade_mean": dv.groupby(["model", "status", "division", "decade"])[["qwk", "lwk"]].mean().reset_index(),
    }
    pooled = []
    for k, g in r.groupby(["model", "status", "n_division"]):
        pooled.append((*k, qwk_scores(g.a_rel, g.p_rel), lwk_scores(g.a_rel, g.p_rel)))
    out["division_pooled"] = pd.DataFrame(pooled, columns=["model", "status", "division", "qwk", "lwk"])
    return out


def movement_categories(res: pd.DataFrame) -> pd.DataFrame:
    """昇降の3つの分類 (実際/予測) を列にして返す。"""
    r = res.copy()
    d_t = r["division"].map(DIV_IDX)
    d_act = r["n_division"].map(DIV_IDX)
    d_pred = r["pred_division"].map(DIV_IDX)
    r["div_act"] = np.sign(d_act - d_t).map({-1: "promoted", 0: "same", 1: "demoted"})       # 階級の昇降
    r["div_pred"] = np.sign(d_pred - d_t).map({-1: "promoted", 0: "same", 1: "demoted"})
    r["dir_act"] = np.sign(r.act_key - r.t_key).map({-1: "up", 0: "same", 1: "down"})         # 同じ階級・枚数・東西なら same
    r["dir_pred"] = np.sign(r.pred_key - r.t_key).map({-1: "up", 0: "same", 1: "down"})
    stat = lambda name: {"Yokozuna": "Y", "Ozeki": "O", "Sekiwake": "S", "Komusubi": "K", "Maegashira": "M", "Juryo": "J"}.get(name, "Ms-")
    r["st_act"] = r["n_rank_name"].map(stat)
    r["st_pred"] = r["pred_rank_name"].map(stat)
    return r


def movement_kappa_tables(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """昇降の分類の重みなし κ。階級の昇降 (a)、枚数・東西の昇降 (b) は場所 t の階級別と年代別、
    関取の地位 (c) は場所 t に関取だった力士についての 7 クラス (Y/O/S/K/M/J/幕下以下)。"""
    r = movement_categories(res)
    r["decade"] = decade_of(r["n_basho_id"])
    specs = {"div_change": ("div_act", "div_pred", r), "direction": ("dir_act", "dir_pred", r),
             "status_sekitori": ("st_act", "st_pred", r[r.division.isin(["Makuuchi", "Juryo"])])}
    out = {}
    for name, (ca, cp, d) in specs.items():
        rows = []
        for (m, s), g in d.groupby(["model", "status"]):
            rows.append((m, s, "全体", kappa_unweighted(g[ca], g[cp]), len(g)))
            for div, gg in g.groupby("division"):
                rows.append((m, s, div, kappa_unweighted(gg[ca], gg[cp]), len(gg)))
            for dec, gg in g.groupby("decade"):
                rows.append((m, s, dec, kappa_unweighted(gg[ca], gg[cp]), len(gg)))
        out[name] = pd.DataFrame(rows, columns=["model", "status", "group", "kappa", "n"])
    return out
