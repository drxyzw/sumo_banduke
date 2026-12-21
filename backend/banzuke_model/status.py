"""地位 (横綱・大関) の身分ルール。ルールベースと分類器 (昇進) を用意する。"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# 昇進分類器 (LightGBM) のスレッド数 (環境変数 BANZUKE_N_JOBS または --n-jobs で変更。既定 4)
N_JOBS = int(os.environ.get("BANZUKE_N_JOBS", 4))

# 分類器の特徴量
PROMO_FEATURES = ["wins", "losses", "net", "absences", "full_kyujo", "class_idx", "pos_a", "pos_b", "yusho", "jun_yusho", "sansho",
                  "p1_wins", "p2_wins", "w3", "sanyaku_w3", "sanyaku_n3", "p1_yusho", "kosho_era", "year", "n_O_t", "n_Y_t",
                  "p1_class_idx", "p2_class_idx"]


YO_YUSHO_FROM = "200001"   # この場所以降は 同じ勝ち星なら優勝者が上、新横綱は継続する横綱の下


def yo_order(wins, yusho, full_kyujo, pos, target_basho: str, new_yokozuna=None, tiebreak=None) -> np.ndarray:
    """横綱どうし・大関どうしの序列 (上位から) の並べ替え位置を返す。横綱群・大関群のそれぞれに別々に呼ぶ。

    - 1999年11月場所までの対象場所: 勝ち星 → 全休は下 (出場して全敗・0勝は全休より上) → 前場所の位置 (上が先)
    - 2000年1月場所以降: 勝ち星 → 優勝 → 全休は下 → 前場所の位置。さらに new_yokozuna (今回新たに横綱になる者) は継続する横綱のさらに下。
    全休 (full_kyujo==1) だけを扱う。pos は大きいほど上位。target_basho は予想する次場所 ('YYYYMM'。力士の行からは取らない)。
    出典 (準公式: 二次資料): https://ja.wikipedia.org/wiki/番付 , https://dohyounomokugekisya.net/archives/18675.html
    """
    n = len(wins)
    w = np.nan_to_num(np.asarray(wins, float))
    fk = np.nan_to_num(np.asarray(full_kyujo, float)) > 0
    ps = np.nan_to_num(np.asarray(pos, float))
    tb = np.zeros(n) if tiebreak is None else np.asarray(tiebreak, float)   # 最後の同点処理 (番付順など。小さい方が上)
    keys = [tb, -ps, fk.astype(int)]          # lexsort は最後のキーが最優先
    if target_basho >= YO_YUSHO_FROM:
        keys.append(-(np.nan_to_num(np.asarray(yusho, float)) > 0).astype(int))
    keys.append(-w)
    if target_basho >= YO_YUSHO_FROM and new_yokozuna is not None:
        keys.append(np.asarray(new_yokozuna, bool).astype(int))
    return np.lexsort(keys)


def yo_rank_score(df: pd.DataFrame, target_basho: str, pos_col: str, new_yokozuna=None) -> np.ndarray:
    """yo_order の結果を 『大きいほど上位』 の重複しない点数 (最上位 0、以下 -1, -2, ...) にして df の行順に返す。"""
    order = yo_order(df["wins"], df["yusho"], df["full_kyujo"], df[pos_col], target_basho, new_yokozuna,
                     df["banzuke_order"] if "banzuke_order" in df else None)
    score = np.empty(len(df))
    score[order] = -np.arange(len(df), dtype=float)
    return score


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
    """大関の陥落ルール (今場所も負け越し/全休 = o_fail_now が前提)。

    - 1969年7月場所以降: 前場所も大関で失敗 (角番, kadoban) → 2場所連続の負け越しで関脇へ陥落。
    - 1969年5月場所まで (年6場所制の 1958年〜): 2場所前・前場所・今場所の3場所連続で大関として失敗 (kadoban2) → 陥落。
      旧制度の陥落は 松登 (1959-01) と 若羽黒 (1962-01) の2例のみ。特例復帰は無い。
    出典 (準公式: 報道・二次資料): https://ja.wikipedia.org/wiki/角番 , https://spaia.jp/column/sumo/23518
    """
    # 新型コロナ関連の休場で据え置かれた大関 (covid_hold) はその場所を失敗に数えず、角番の状態も引き継ぐ (o_fail_now_h, kadoban_h。dataset.add_hold_aware_ozeki)。
    # この列が無い表 (古い保存データ) は従来どおり o_fail_now, kadoban を使う
    fail = tr["o_fail_now_h"] if "o_fail_now_h" in tr.columns else tr["o_fail_now"]
    kad = tr["kadoban_h"] if "kadoban_h" in tr.columns else tr["kadoban"]
    base = (tr["class_idx"] == 1) & (fail == 1)
    new_rule = (tr["basho_id"] >= "196907") & (kad == 1)
    old_rule = (tr["basho_id"] < "196907") & (tr["kadoban2"] == 1)
    return base & (new_rule | old_rule)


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
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbosity=-1, n_jobs=N_JOBS, random_state=0)
        self.m.fit(X[PROMO_FEATURES], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            return np.full(len(X), self.const)
        return self.m.predict_proba(X[PROMO_FEATURES])[:, 1]


def rule_groups(tr: pd.DataFrame) -> np.ndarray:
    """地位ルール (rules) による順位群: 0=横綱群, 1=大関群 (陥落者を除き昇進者を含む), 2=その他。"""
    cls = tr["class_idx"].to_numpy()
    grp = np.full(len(tr), 2)
    grp[cls == 0] = 0
    grp[(cls == 1) & ~rule_ozeki_demoted(tr).to_numpy()] = 1
    grp[rule_promote_yokozuna(tr).to_numpy() & (cls == 1)] = 0
    grp[rule_promote_ozeki(tr).to_numpy() & (cls >= 2) & (cls <= 4)] = 1
    return grp
