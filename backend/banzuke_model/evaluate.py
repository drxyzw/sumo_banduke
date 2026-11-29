"""ウォークフォワード評価: 各対象場所 t+1 について、t+1 より前に結果が分かっている遷移だけで学習して予測し、
番付 (オラクルのスロット構造) へ割り当てて、順位の一致度を測る。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .assign import assign_to_slots, order_continuing
from .status import (PromoClassifier, PROMO_FEATURES, add_counts, promo_candidates, promo_label, rule_ozeki_demoted,
                     rule_promote_ozeki, rule_promote_yokozuna)

TRAIN_GROUPS = {"Y": "YO", "O": "YO", "SKM": "SKM", "J": "J", "Ms": "Ms", "Sd": "Sd", "Jd": "Jd", "Jk": "Jk"}
MIN_TRAIN = 150


def blocks(tr: pd.DataFrame, start: str, every: int = 6):
    """対象場所をカレンダー年ごとのブロックに分ける (年に1回再学習 = every 場所ぶん)。"""
    tgt = sorted(tr.n_basho_id.unique())
    tgt = [b for b in tgt if b >= start]
    out = {}
    for b in tgt:
        out.setdefault(b[:4], []).append(b)
    return list(out.values())


def fit_predict_block(tr, X, y_all, scale, model_names, block, window_years):
    """ブロックの先頭より前の遷移だけで学習し、ブロック内の全遷移を予測する。"""
    first = block[0]
    in_block = tr.n_basho_id.isin(block).to_numpy()
    train_mask = (tr.n_basho_id < first).to_numpy()
    if window_years:
        train_mask = train_mask & (tr.n_basho_id.str[:4].astype(int) >= int(first[:4]) - window_years).to_numpy()
    y = y_all
    preds = {m: np.full(len(tr), np.nan) for m in model_names}
    grp = tr.model_div.map(TRAIN_GROUPS).to_numpy()
    for g in sorted(set(grp)):
        gm = grp == g
        tm = train_mask & gm & ~np.isnan(y)
        pm = in_block & gm
        if not pm.any():
            continue
        for m in model_names:
            if tm.sum() < MIN_TRAIN and m not in ("stay", "net_half"):
                mdl = M.make("net_half")
            else:
                mdl = M.make(m).fit(X[tm], y[tm])
            preds[m][pm] = mdl.predict(X[pm])
    return preds


def run_predictions(tr, scale, model_names, start="196501", window_years=None, log=print):
    X = M.prep(tr)
    y = tr[f"d_{scale}"].to_numpy()
    preds = {m: np.full(len(tr), np.nan) for m in model_names}
    t0 = time.time()
    for blk in blocks(tr, start):
        p = fit_predict_block(tr, X, y, scale, model_names, blk, window_years)
        idx = tr.n_basho_id.isin(blk).to_numpy()
        for m in model_names:
            preds[m][idx] = p[m][idx]
        log(f"  block {blk[0][:4]} done ({time.time() - t0:.0f}s)")
    return preds


def promo_predictions(tr, start="196501", log=print):
    """大関昇進・横綱昇進の分類器をウォークフォワードで学習し、候補の確率を返す。"""
    tr = add_counts(tr)
    out = {}
    for tgt in ("O", "Y"):
        cand = promo_candidates(tr, tgt).to_numpy()
        lab = promo_label(tr, tgt).to_numpy()
        prob = np.full(len(tr), np.nan)
        for blk in blocks(tr, start):
            first = blk[0]
            tm = cand & (tr.n_basho_id < first).to_numpy()
            pm = cand & tr.n_basho_id.isin(blk).to_numpy()
            if not pm.any():
                continue
            clf = PromoClassifier().fit(tr[tm], lab[tm])
            prob[pm] = clf.predict_proba(tr[pm])
        out[tgt] = prob
    return tr, out


def status_groups(tr, mode, promo_prob=None):
    """力士ごとの順位群 (0=横綱群, 1=大関群, 2=その他) と群内スコア。

    mode: 'none' = 地位ルールを使わず予測位置だけで並べる / 'rules' = ルールベース / 'clf' = 昇進のみ分類器。
    横綱は降格しない。大関は角番失敗で陥落。昇進は rules / clf で判定する。
    """
    n = len(tr)
    grp = np.full(n, 2)
    if mode == "none":
        return grp
    cls = tr["class_idx"].to_numpy()
    grp[cls == 0] = 0
    demoted = rule_ozeki_demoted(tr).to_numpy()
    grp[(cls == 1) & ~demoted] = 1
    if mode == "rules":
        prom_o = rule_promote_ozeki(tr).to_numpy()
        prom_y = rule_promote_yokozuna(tr).to_numpy()
    else:
        prom_o = np.nan_to_num(promo_prob["O"]) >= 0.5
        prom_y = np.nan_to_num(promo_prob["Y"]) >= 0.5
    grp[prom_y & (cls == 1)] = 0
    grp[prom_o & (cls >= 2) & (cls <= 4)] = 1
    return grp


def slot_keys(slots: pd.DataFrame) -> pd.DataFrame:
    """1場所分のスロット表に key と cat_level を足す。

    key = 階級*10000 + 枚数*2 + (西=1)。横綱・大関・関脇・小結も枚数・東西を区別する (張出は枚数2などで別の半枚位置)。
    cat_level = その番付に実在する key を上から数えた 0 始まりの通し番号 (= 半枚単位の位置、東西別)。
    """
    s = slots.copy()
    s["key"] = s["class_idx"] * 10000 + s["rank_number"].fillna(1).astype(int) * 2 + (s["side"] == "West").astype(int)
    s["cat_level"] = s["key"].rank(method="dense").astype(int) - 1
    return s


def assess(tr, st, preds, scale, status_mode, promo_prob=None, start="196501"):
    """各対象場所で割り当て→行ごとの結果を返す (model, status_mode ごと)。"""
    st_by = {b: g for b, g in st.groupby("basho_id")}
    rows = []
    grp_all = status_groups(tr, status_mode, promo_prob)
    for tb, cont in tr[tr.n_basho_id >= start].groupby("n_basho_id"):
        slots = slot_keys(st_by[tb])
        pos = tr.index.get_indexer(cont.index)
        by_r = slots.set_index("rikishi_id")
        dmm = slots.groupby("division")["cat_level"].agg(["min", "max"])
        cont = cont.copy()
        cont["act_cat"] = cont["rikishi_id"].map(by_r["cat_level"])
        cont["act_key"] = cont["rikishi_id"].map(by_r["key"])
        cont["act_dmin"] = cont["n_division"].map(dmm["min"])
        cont["act_dmax"] = cont["n_division"].map(dmm["max"])
        cont["t_key"] = cont["class_idx"] * 10000 + cont["rank_number"].fillna(1).astype(int) * 2 + (cont["side"] == "West").astype(int)
        for m, p in preds.items():
            if np.isnan(p[pos]).any():
                continue
            # a 尺度 (モデル区分内) の d は区分をまたぐ移動を持たないので、番付全体の位置 (b) に足して並べる
            score = cont["pos_b" if scale == "a" else f"pos_{scale}"].to_numpy() + p[pos]
            g = grp_all[pos]
            if status_mode != "none":
                # 横綱・大関群の中は前場所の勝ち星の多い順 (同点は前場所の位置順)。勝ち星を大きな重みにして score に載せる
                score = np.where(g < 2, cont["wins"].to_numpy() * 1000.0 + cont["pos_c"].to_numpy(), score)
            order = order_continuing(cont, score, g)
            res = assign_to_slots(cont, slots, order)
            res["model"] = m
            res["status"] = status_mode
            rows.append(res[["n_basho_id", "rikishi_id", "model", "status", "pred_idx", "act_idx", "pred_slot_order", "n_banzuke_order",
                             "pred_rank_name", "pred_rank_number", "pred_side", "n_rank_name", "n_rank_number", "n_side",
                             "n_division", "n_model_div", "pred_division", "pred_model_div",
                             "division", "class_idx", "pred_cat_level", "pred_key", "act_cat", "act_key", "act_dmin", "act_dmax", "t_key"]])
    return pd.concat(rows, ignore_index=True)


def summarize(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    r = res.copy()
    r["err"] = (r.pred_idx - r.act_idx).abs()
    r["exact_slot"] = (r.pred_slot_order == r.n_banzuke_order).astype(float)
    r["exact_rank"] = ((r.pred_rank_name == r.n_rank_name) & (r.pred_rank_number == r.n_rank_number)).astype(float)
    r["within1"] = (r.err <= 1).astype(float)
    r["decade"] = (r.n_basho_id.str[:4].astype(int) // 10 * 10).astype(str) + "s"
    r["division"] = r.n_division
    r["mdiv"] = r.n_model_div
    g = r.groupby(by)
    out = g.agg(n=("err", "size"), exact_slot=("exact_slot", "mean"), exact_rank=("exact_rank", "mean"),
                within1=("within1", "mean"), mae=("err", "mean")).reset_index()
    return out


def spearman_by(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """場所×階級ごとに 予測順位 と 実際の順位 のスピアマン相関を取り、by で平均する。"""
    r = res.copy()
    r["decade"] = (r.n_basho_id.str[:4].astype(int) // 10 * 10).astype(str) + "s"
    r["division"] = r.n_division

    def rho(d):
        if len(d) < 5:
            return np.nan
        return d["pred_idx"].rank().corr(d["act_idx"].rank())
    cor = r.groupby(["model", "status", "n_basho_id", "decade", "division"]).apply(rho, include_groups=False).rename("rho").reset_index()
    return cor.groupby(by)["rho"].mean().reset_index()
