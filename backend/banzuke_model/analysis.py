"""仮説検定 (横綱・大関の序列) と 昇進・陥落ルールの評価。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import blocks
from .status import (PromoClassifier, add_counts, promo_candidates, promo_label, rule_ozeki_demoted, rule_promote_ozeki,
                     rule_promote_yokozuna, yo_order)


def decade(b: pd.Series) -> pd.Series:
    return (b.str[:4].astype(int) // 10 * 10).astype(str) + "s"


def order_hypothesis(tr: pd.DataFrame) -> dict:
    """横綱どうし・大関どうしの次場所の序列は『前場所の勝ち星の多い順、同数なら前場所の位置順』か。

    場所 t と t+1 のどちらも同じ地位にいる力士 (2人以上) を対象に、順序の完全一致と全ペアの一致率を見る。
    規則A = (勝ち星, 前場所の位置)、規則B = (勝ち星, 優勝, 前場所の位置)、規則C = 採用した規則 (status.yo_order: 1999年まで 勝ち星 → 全休は下 → 前場所の位置、
    2000年以降 勝ち星 → 優勝 → 全休は下 → 前場所の位置。新横綱を含めない継続者だけの比較なので新横綱の扱いはここでは効かない)。
    規則Cは同じデータを見ながら決めたので、この一致率は標本内の数字。
    """
    out = {}
    exceptions = []
    variants = {"A": ["wins", "pos_b"], "B": ["wins", "yusho", "pos_b"], "C": None}
    for name, cls in (("Yokozuna", 0), ("Ozeki", 1)):
        d = tr[(tr.class_idx == cls) & (tr.n_rank_name == name)]
        for vname, keys in variants.items():
            rows = []
            for b, g in d.groupby("n_basho_id"):
                if len(g) < 2:
                    continue
                if keys is None:
                    g = g.sort_values("n_banzuke_order")   # 同点の最後の決め手を固定するため
                    pred = g["rikishi_id"].to_numpy()[yo_order(g["wins"], g["yusho"], g["full_kyujo"], g["pos_b"], b)].tolist()
                else:
                    pred = g.sort_values(keys, ascending=[False] * len(keys))["rikishi_id"].tolist()
                act = g.sort_values("n_banzuke_order")["rikishi_id"].tolist()
                pr = {r: i for i, r in enumerate(pred)}
                ac = {r: i for i, r in enumerate(act)}
                ids = list(pr)
                n = c = 0
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        n += 1
                        c += (pr[ids[i]] < pr[ids[j]]) == (ac[ids[i]] < ac[ids[j]])
                hit = pred == act
                rows.append((b, len(g), hit, c / n))
                if not hit:
                    exceptions.append({"rule": vname, "group": name, "target_basho": b, "n": len(g),
                                       "predicted_order": [int(x) for x in pred], "actual_order": [int(x) for x in act],
                                       "wins_t": {int(r): int(w) for r, w in zip(g.rikishi_id, g.wins)},
                                       "full_kyujo_t": [int(r) for r, k in zip(g.rikishi_id, g.full_kyujo) if k]})
            o = pd.DataFrame(rows, columns=["b", "n", "hit", "conc"])
            o["decade"] = decade(o.b)
            tab = o.groupby("decade").agg(basho=("hit", "size"), exact_order_rate=("hit", "mean"), pair_concordance=("conc", "mean")).round(4)
            out[f"{name}_{vname}"] = {"by_decade": tab.reset_index().to_dict("records"),
                                      "overall": {"basho": int(len(o)), "exact_order_rate": round(float(o.hit.mean()), 4),
                                                  "pair_concordance": round(float(o.conc.mean()), 4)}}
    out["exceptions"] = exceptions
    return out


def _prf(y, p):
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None}


def status_eval(tr: pd.DataFrame, start: str = "196501", log=print) -> dict:
    """横綱・大関の地位ルールの評価 (遷移データの継続者のみ)。昇進分類器はウォークフォワードで学習。"""
    tr = add_counts(tr)
    out = {}
    # 1) 横綱は降格しない
    y = tr[tr.class_idx == 0]
    out["yokozuna_stays_yokozuna"] = {"n": int(len(y)), "rate": round(float((y.n_rank_name == "Yokozuna").mean()), 4),
                                      "exceptions": y[y.n_rank_name != "Yokozuna"][["basho_id", "rikishi_id", "n_rank_name"]].to_dict("records")}
    # 2) 大関の角番陥落ルール (継続した大関のみ)
    o = tr[tr.class_idx == 1].copy()
    o["demoted_actual"] = (o.n_rank_name != "Ozeki") & (o.n_rank_name != "Yokozuna")
    o["demoted_rule"] = rule_ozeki_demoted(o)
    o["decade"] = decade(o.basho_id)
    out["ozeki_demotion_rule"] = {"overall": _prf(o.demoted_actual.to_numpy(), o.demoted_rule.to_numpy()),
                                  "by_decade": {k: _prf(g.demoted_actual.to_numpy(), g.demoted_rule.to_numpy()) for k, g in o.groupby("decade")},
                                  "n_ozeki_rows": int(len(o))}
    # 3) 昇進: ルール vs 分類器 (ウォークフォワード)
    for tgt, rule in (("O", rule_promote_ozeki), ("Y", rule_promote_yokozuna)):
        cand = promo_candidates(tr, tgt).to_numpy()
        lab = promo_label(tr, tgt).to_numpy().astype(bool)
        # 実際の昇進 = 次場所がその地位で、場所 t にはそれより下 (大関昇進なら 関脇〜前頭、横綱昇進なら 大関 (関脇以下からの昇進は稀なので別集計))
        src = tr.class_idx.between(2, 4) if tgt == "O" else (tr.class_idx >= 1)
        actual = lab & src.to_numpy()
        prob = np.full(len(tr), np.nan)
        for blk in blocks(tr, start):
            first = blk[0]
            tm = cand & (tr.n_basho_id < first).to_numpy()
            pm = cand & tr.n_basho_id.isin(blk).to_numpy()
            if pm.any():
                prob[pm] = PromoClassifier().fit(tr[tm], lab[tm].astype(int)).predict_proba(tr[pm])
        ev = (tr.n_basho_id >= start).to_numpy()
        pr_rule = rule(tr).to_numpy() & ev
        pr_clf = (np.nan_to_num(prob) >= 0.5) & ev
        d = decade(tr.n_basho_id).to_numpy()
        res = {"actual_promotions": int((actual & ev).sum()),
               "rule": _prf(actual & ev, pr_rule), "classifier": _prf(actual & ev, pr_clf), "by_decade": {}}
        for k in sorted(set(d[ev])):
            m = ev & (d == k)
            res["by_decade"][k] = {"actual": int((actual & m).sum()), "rule": _prf(actual & m, pr_rule & m),
                                   "classifier": _prf(actual & m, pr_clf & m)}
        out[f"promotion_to_{tgt}"] = res
    return out


def ozeki_ordered_logit(tr: pd.DataFrame) -> dict:
    """大関の次場所の地位 (陥落 < 据え置き < 横綱昇進) を順序ロジットで。小さな離散目的変数にだけ使う。

    角番ルールは決定論的 (完全分離に近い) なので、角番・今場所の負け越しは特徴に入れず、
    『ルールでは決まらない部分』(今場所の勝ち星・優勝・前場所の成績・時代) の効き方を見る。
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    o = tr[tr.class_idx == 1].copy()
    o["y"] = np.select([o.n_rank_name == "Yokozuna", o.n_rank_name == "Ozeki"], [2, 1], default=0)
    o["post1969"] = (o.basho_id >= "196907").astype(int)
    feats = ["wins", "yusho", "p1_wins", "full_kyujo", "post1969"]
    d = o.dropna(subset=["p1_wins"]).copy() if o.p1_wins.isna().any() else o
    d = d.copy()
    d["p1_wins"] = d["p1_wins"].fillna(d["wins"])
    out = {"n": int(len(d)), "class_counts": {int(k): int(v) for k, v in d.y.value_counts().items()}}
    try:
        res = OrderedModel(d["y"], d[feats].astype(float), distr="logit").fit(method="bfgs", disp=False, maxiter=500)
        out["coef"] = {k: round(float(v), 3) for k, v in res.params.items()}
        out["se"] = {k: round(float(v), 3) for k, v in res.bse.items()}
        pred = res.predict(d[feats].astype(float)).to_numpy().argmax(axis=1)
        out["accuracy"] = round(float((pred == d.y.to_numpy()).mean()), 4)
        out["baseline_majority_accuracy"] = round(float((d.y == 1).mean()), 4)
        dec = decade(d.basho_id)
        out["accuracy_by_decade"] = {k: round(float((pred[(dec == k).to_numpy()] == d.y[dec == k].to_numpy()).mean()), 3)
                                     for k in sorted(set(dec))}
    except Exception as e:  # 収束しない場合は理由を残す
        out["error"] = repr(e)
    return out
