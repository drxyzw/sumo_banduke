"""地位 (横綱・大関) の身分ルール。ルールベースと分類器 (昇進) を用意する。"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 分類器の特徴量
PROMO_FEATURES = ["wins", "losses", "net", "absences", "full_kyujo", "class_idx", "pos_a", "pos_b", "yusho", "jun_yusho", "sansho",
                  "p1_wins", "p2_wins", "w3", "sanyaku_w3", "sanyaku_n3", "p1_yusho", "kosho_era", "year", "n_O_t", "n_Y_t",
                  "p1_class_idx", "p2_class_idx"]


def add_counts(tr: pd.DataFrame) -> pd.DataFrame:
    """場所 t の大関・横綱の人数 (継続しない者も含めた場所全体の人数は使わず、ここでは継続者数で近似しない)。

    遷移データには継続者しか無いので、n_O_t/n_Y_t は「継続者のうち場所 t で大関/横綱だった人数」。
    """
    tr = tr.copy()
    tr["n_O_t"] = tr.groupby("basho_id")["class_idx"].transform(lambda s: (s == 1).sum())
    tr["n_Y_t"] = tr.groupby("basho_id")["class_idx"].transform(lambda s: (s == 0).sum())
    return tr


# ---- ルール ----
def rule_ozeki_demoted(tr: pd.DataFrame) -> pd.Series:
    """大関の角番ルール: 前場所も負け越し (角番) で、今場所も負け越し/全休 → 関脇へ陥落。

    角番制度は 1969年7月場所から (それ以前は連続負け越しでも陥落しなかった: 1960年代の誤検出の大半)。
    """
    return (tr["basho_id"] >= "196907") & (tr["class_idx"] == 1) & (tr["kadoban"] == 1) & (tr["o_fail_now"] == 1)


def rule_promote_ozeki(tr: pd.DataFrame) -> pd.Series:
    """三役 3場所で合計33勝以上かつ今場所10勝以上 (関脇・小結・前頭の力士が対象)。

    特例復帰 (1969年7月場所以降): 大関から関脇に陥落した翌場所に10勝以上すれば大関に復帰する。
    """
    base = tr["class_idx"].between(2, 4) & (tr["sanyaku_n3"] >= 3) & (tr["sanyaku_w3"] >= 33) & (tr["wins"] >= 10)
    special_return = (tr["basho_id"] >= "196907") & (tr["p1_class_idx"] == 1) & (tr["class_idx"] == 2) & (tr["wins"] >= 10)
    return base | special_return


def rule_promote_yokozuna(tr: pd.DataFrame) -> pd.Series:
    """大関で2場所連続優勝 (または今場所優勝で前場所13勝以上・今場所13勝以上)。"""
    return (tr["class_idx"] == 1) & (tr["yusho"] == 1) & ((tr["p1_yusho"] == 1) | (tr["p1_wins"] >= 13)) & (tr["wins"] >= 13)


# ---- 分類器 (昇進) ----
def promo_candidates(tr: pd.DataFrame, target: str) -> pd.Series:
    if target == "O":     # 大関昇進の候補: 関脇・小結・前頭で勝ち越した力士
        return tr["class_idx"].between(2, 4) & (tr["wins"] >= 8)
    if target == "Y":     # 横綱昇進の候補: 大関
        return tr["class_idx"] == 1
    raise ValueError(target)


def promo_label(tr: pd.DataFrame, target: str) -> pd.Series:
    return (tr["n_rank_name"] == ("Ozeki" if target == "O" else "Yokozuna")).astype(int)


class PromoClassifier:
    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        import lightgbm as lgb
        if y.sum() < 5:
            self.const = float(y.mean()) if len(y) else 0.0
            self.m = None
            return self
        self.m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=5,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbosity=-1, n_jobs=4, random_state=0)
        self.m.fit(X[PROMO_FEATURES], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            return np.full(len(X), self.const)
        return self.m.predict_proba(X[PROMO_FEATURES])[:, 1]
