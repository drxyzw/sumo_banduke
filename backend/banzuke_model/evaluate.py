"""ウォークフォワード評価: 各対象場所 t+1 について、t+1 より前に結果が分かっている遷移だけで学習して予測し、
場所 t までの情報から予想した次場所の枠の表 (structure.py) へ割り当てて、実際の番付との一致度を測る。
参考として、実際の次場所の枠の並びに入れる評価 (structure='actual') も用意している (次場所の番付を見ないと分からない情報を使うので甘い評価)。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .structure import (build_structure, dropoff_history, entrants_of, jonokuchi_history, predict_dropoff, sanyaku_history,
                        sanyaku_rule_choose, slot_counts)
from .assign import assign_to_slots, assign_to_structure, order_continuing
from .status import (PromoClassifier, PROMO_FEATURES, add_counts, promo_candidates, promo_label, rule_ozeki_demoted,
                     rule_groups, rule_promote_ozeki, rule_promote_yokozuna, yo_rank_score)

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
    cat_level = 0 始まりの通し番号 (= 半枚単位の位置、東西別)。
    実際の番付 (banzuke_order 列がある表) では、番付の並び順 (banzuke_order) で数える。幕下の付出などで同じ (階級, 枚数, 東西) の力士が
    複数いる場合も、それぞれ別の位置になる。予想した枠の表 (banzuke_order 列なし) は key が重ならないので key の順位で数える。
    """
    s = slots.copy()
    s["key"] = s["class_idx"] * 10000 + s["rank_number"].fillna(1).astype(int) * 2 + (s["side"] == "West").astype(int)
    if "banzuke_order" in s.columns and s["banzuke_order"].notna().all():
        s["cat_level"] = s["banzuke_order"].rank(method="first").astype(int) - 1
    else:
        s["cat_level"] = s["key"].rank(method="dense").astype(int) - 1
    return s


def make_context(tr, st):
    """予想した枠の表を作るための、過去の場所から当てはめた情報 (序ノ口の人数の式、番付外への転落のルール、関脇・小結の枠の決め方の履歴)。"""
    return {"jk": jonokuchi_history(tr, st), "drop": dropoff_history(st), "sk": sanyaku_history(tr, st, rule_groups(tr)),
            "st_by": {b: g for b, g in st.groupby("basho_id")}}


def prepare_target(tb, cont, g, status_mode, ctx):
    """次場所 tb の予想に使う力士の集まり (pool) と、予想した枠の表を作る。

    - 引退が公表されている力士は含めない (cont にも ghost にも入らない)。
    - 引退の発表が無いのに次場所に載らなかった力士 (番付外への転落) は、ルール (dropoff_rule) で転落と予想されなかったものを ghost として pool に残す
      (枠の予想の中では席を占めるが、評価の行には入らない)。転落と予想したのに実際は載った力士 (missed) は評価の行から外す。
    戻り値: dict(pool, grp, ghost (pool の各行が ghost か), keep (cont の各行が評価に残るか), struct, stats)
    """
    st_by = ctx["st_by"]
    t_b = cont["basho_id"].iloc[0]
    t_rows = st_by[t_b]
    drop = predict_dropoff(t_rows, ctx["drop"], t_b)
    if status_mode != "none" and "covid_hold" in t_rows.columns:
        drop = drop & (t_rows["covid_hold"].to_numpy() != 1)        # 新型コロナ関連の休場で据え置かれる力士は、全休でも番付外へ転落しない
    drop_ids = set(t_rows["rikishi_id"][drop])
    keep = ~cont["rikishi_id"].isin(drop_ids).to_numpy()
    unann = t_rows[(~t_rows["rikishi_id"].isin(set(cont["rikishi_id"]))) & (t_rows["retire_known"] == 0)]
    ghosts = unann[~unann["rikishi_id"].isin(drop_ids)].reindex(columns=cont.columns)
    pool = pd.concat([cont[keep], ghosts], ignore_index=True)
    ghost = np.r_[np.zeros(int(keep.sum()), bool), np.ones(len(ghosts), bool)]
    grp = np.r_[g[keep], np.full(len(ghosts), 2)]
    t_sizes = t_rows.groupby("division").size().to_dict()
    n_jk = int(((t_rows["division"] == "Jonokuchi") & (t_rows["retire_known"] == 0)).sum())
    ent = entrants_of(st_by[tb], set(t_rows["rikishi_id"]))
    rule = sanyaku_rule_choose(ctx["sk"], tb)
    struct = slot_keys(build_structure(tb, t_sizes, pool, grp, status_mode, ent, ctx["jk"], rule, n_jk))
    stats = {"n_unann_leave": len(unann), "n_dropoff_pred": int(len(drop_ids & set(t_rows["rikishi_id"][t_rows["retire_known"] == 0]))),
             "n_ghost": len(ghosts), "n_missed": int((~keep).sum())}
    return {"pool": pool, "grp": grp, "ghost": ghost, "keep": keep, "struct": struct, "stats": stats}


def hold_pin(pool: pd.DataFrame, g: np.ndarray, ghost: np.ndarray, status_mode: str):
    """新型コロナ関連の休場で据え置かれた力士 (関脇以下で、横綱・大関・昇進の群に入らない者) の印。status 'none' と、該当者のいない場所は None。"""
    if status_mode == "none" or "covid_hold" not in pool.columns:
        return None
    pin = (pool["covid_hold"].fillna(0).to_numpy() == 1) & (pool["class_idx"].fillna(0).to_numpy() >= 2) & (g == 2) & ~ghost
    return pin if pin.any() else None


def assess(tr, st, preds, scale, status_mode, promo_prob=None, start="196501", structure="pred"):
    """各対象場所で割り当て→行ごとの結果を返す (model, status_mode ごと)。

    structure='pred' (通常): 場所 t までの情報から予想した枠の表に割り当てる。'actual' (参考): 実際の次場所の枠の並びに割り当てる。
    """
    ctx = make_context(tr, st)
    st_by = ctx["st_by"]
    rows = []
    grp_all = status_groups(tr, status_mode, promo_prob)
    cols = ["n_basho_id", "rikishi_id", "model", "status", "pred_idx", "act_idx", "pred_slot_order", "n_banzuke_order",
            "pred_rank_name", "pred_rank_number", "pred_side", "n_rank_name", "n_rank_number", "n_side",
            "n_division", "n_model_div", "pred_division", "pred_model_div",
            "division", "class_idx", "pred_cat_level", "pred_key", "act_cat", "act_key", "act_dmin", "act_dmax",
            "pred_dmin", "pred_dmax", "t_key"]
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
        g = grp_all[pos]
        if structure == "pred":
            tg = prepare_target(tb, cont, g, status_mode, ctx)
            pool, struct, ghost, keep, g = tg["pool"], tg["struct"], tg["ghost"], tg["keep"], tg["grp"]
            pdm = struct.groupby("division")["cat_level"].agg(["min", "max"])
            pool["pred_dmin"] = pool["n_division"].map(pdm["min"])
            pool["pred_dmax"] = pool["n_division"].map(pdm["max"])
        else:
            pool, ghost, keep = cont, np.zeros(len(cont), bool), np.ones(len(cont), bool)
            pool["pred_dmin"], pool["pred_dmax"] = pool["act_dmin"], pool["act_dmax"]
        for m, p in preds.items():
            if np.isnan(p[pos]).any():
                continue
            d = np.r_[p[pos][keep], np.zeros(int(ghost.sum()))]       # 番付外に転落したのに載ると予想した力士 (ghost) は 位置の変化 0 で並べる
            # a 尺度 (モデル区分内) の d は区分をまたぐ移動を持たないので、番付全体の位置 (b) に足して並べる
            score = pool["pos_b" if scale == "a" else f"pos_{scale}"].to_numpy() + d
            if status_mode != "none":
                # 横綱群・大関群の中の序列
                # (勝ち星 → [2000年〜 優勝] → 全休は下 → 前場所の位置。2000年〜は新横綱が最下位。status.yo_order)。群内の順位を点数にして載せる
                score = score.copy()
                for gi in (0, 1):
                    gm = g == gi
                    if gm.any():
                        sub = pool[gm]
                        score[gm] = yo_rank_score(sub, tb, "pos_c", (sub["class_idx"].to_numpy() != 0) if gi == 0 else None)
            order = order_continuing(pool, score, g)
            if structure == "pred":
                res = assign_to_structure(pool, struct, order, hold_pin(pool, g, ghost, status_mode))
                res = res[~res["ghost_flag"]].copy()
                res["pred_idx"] = np.arange(len(res))
                res["act_idx"] = res["n_banzuke_order"].rank(method="first").astype(int).to_numpy() - 1
            else:
                res = assign_to_slots(pool, slots, order)
            res["model"] = m
            res["status"] = status_mode
            rows.append(res[cols])
    return pd.concat(rows, ignore_index=True)


COUNT_COLS = ["Yokozuna", "Ozeki", "Sekiwake", "Komusubi", "Maegashira", "n_Makuuchi", "n_Juryo", "n_Makushita", "n_Sandanme",
              "n_Jonidan", "n_Jonokuchi"]
DROP_COLS = ["n_unann_leave", "n_dropoff_pred", "n_ghost", "n_missed"]


def slot_count_table(tr, st, status_mode, promo_prob=None, start="196501"):
    """対象場所ごとに、予想した枠の数 (pred_*) と実際の枠の数 (act_*)、番付外への転落の予想の当たり方を並べた表 (モデルによらないので1場所1行)。"""
    ctx = make_context(tr, st)
    grp_all = status_groups(tr, status_mode, promo_prob)
    rows = []
    for tb, cont in tr[tr.n_basho_id >= start].groupby("n_basho_id"):
        g = grp_all[tr.index.get_indexer(cont.index)]
        tg = prepare_target(tb, cont, g, status_mode, ctx)
        pc = slot_counts(tg["struct"])
        ac = slot_counts(ctx["st_by"][tb])
        row = {"n_basho_id": tb, "status": status_mode, **tg["stats"]}
        for c in COUNT_COLS:
            row[f"pred_{c}"] = int(pc.get(c, 0))
            row[f"act_{c}"] = int(ac.get(c, 0))
        rows.append(row)
    return pd.DataFrame(rows)


def dropoff_accuracy(tab: pd.DataFrame) -> pd.DataFrame:
    """番付外への転落 (引退の発表が無いのに次場所に載らない力士) の予想の当たり方。年代ごとの、実際の人数・予想して当たった人数・外れて載った人数・見逃した人数。"""
    t = tab.drop_duplicates("n_basho_id").copy()
    t["decade"] = (t.n_basho_id.str[:4].astype(int) // 10 * 10).astype(str) + "s"
    t["hit"] = t.n_unann_leave - t.n_ghost
    out = []
    for dec, g in list(t.groupby("decade")) + [("all", t)]:
        hit, fp, fn = int(g.hit.sum()), int(g.n_missed.sum()), int(g.n_ghost.sum())
        out.append({"decade": dec, "n_basho": len(g), "dropped": int(g.n_unann_leave.sum()), "predicted_hit": hit, "predicted_but_stayed": fp,
                    "missed": fn, "precision": hit / max(hit + fp, 1), "recall": hit / max(hit + fn, 1)})
    return pd.DataFrame(out)


def slot_count_accuracy(tab: pd.DataFrame) -> pd.DataFrame:
    """枠の数の当たり方: 年代・status ごとに、各枠で 予想=実際 の割合 (exact_*) と 平均絶対誤差 (mae_*)、予想の平均と実際の平均。"""
    t = tab.copy()
    t["decade"] = (t.n_basho_id.str[:4].astype(int) // 10 * 10).astype(str) + "s"
    out = []
    for key, g in list(t.groupby(["status", "decade"])) + list(t.groupby("status")):
        st_, dec = key if isinstance(key, tuple) else (key, "all")
        row = {"status": st_, "decade": dec, "n": len(g)}
        for c in COUNT_COLS:
            d = g[f"pred_{c}"] - g[f"act_{c}"]
            row[f"exact_{c}"] = float((d == 0).mean())
            row[f"mae_{c}"] = float(d.abs().mean())
            row[f"pred_mean_{c}"] = float(g[f"pred_{c}"].mean())
            row[f"act_mean_{c}"] = float(g[f"act_{c}"].mean())
        out.append(row)
    return pd.DataFrame(out)


def summarize(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    r = res.copy()
    r["err"] = (r.pred_cat_level - r.act_cat).abs()          # 半枚単位の位置の差 (それぞれの番付での通し位置)
    r["exact_slot"] = (r.err == 0).astype(float)                    # 完全一致 = 同じ位置 (±1枠以内の部分集合になるよう、3つの指標を同じ位置の差で測る)
    r["exact_label"] = (r.pred_key == r.act_key).astype(float)      # 参考: 地位・枚数・東西の呼び名まで同じ
    r["exact_rank"] = ((r.pred_rank_name == r.n_rank_name) & (r.pred_rank_number == r.n_rank_number)).astype(float)
    r["within1"] = (r.err <= 1).astype(float)
    r["decade"] = (r.n_basho_id.str[:4].astype(int) // 10 * 10).astype(str) + "s"
    r["division"] = r.n_division
    r["mdiv"] = r.n_model_div
    g = r.groupby(by)
    out = g.agg(n=("err", "size"), exact_slot=("exact_slot", "mean"), exact_rank=("exact_rank", "mean"), exact_label=("exact_label", "mean"),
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
