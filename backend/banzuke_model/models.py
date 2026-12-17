"""d = pos(t+1) - pos(t) を予測するモデル群 (モデル区分ごとに1つずつ当てはめる)。

ベースライン: stay (d=0)、net_half (1勝ち越しにつき半枚=0.5、取組数で15日換算)、net_fit (区分ごとに傾きを学習)
回帰: ridge 線形 (交互作用あり)、LightGBM、ランダムフォレスト
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# LightGBM / ランダムフォレストのスレッド数 (環境変数 BANZUKE_N_JOBS または --n-jobs で変更。既定 3)
N_JOBS = int(os.environ.get("BANZUKE_N_JOBS", 3))

FEATURES = [
    "pos_a", "pos_b", "pos_c", "class_idx", "rank_number", "west", "tsukedashi",
    "wins", "losses", "absences", "draws", "sched", "net", "win_rate", "kk", "mk", "full_kyujo", "kyujo_any",
    "yusho", "jun_yusho", "sansho", "shukun", "kanto", "gino",
    "p1_wins", "p1_losses", "p1_net", "p1_pos_c", "p1_absences", "p1_full_kyujo", "p1_yusho", "present_p1",
    "p2_wins", "p2_net", "p2_pos_c", "p2_full_kyujo", "present_p2",
    "w3", "net3", "sanyaku_w3", "sanyaku_n3", "kadoban", "o_fail_now",
    "kosho_era", "kosho_ozeki_era", "year", "month",
    "n_div_t", "n_div_next", "d_cap", "n_leave_div", "n_leave_mdiv", "n_strong_below",
    "age", "career_basho", "n_seen",
]


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """特徴量行列 (欠損は NaN のまま。線形・RF 用の補完は fill_for_linear で行う)。"""
    X = pd.DataFrame(index=df.index)
    d = df.copy()
    d["west"] = (d["side"] == "West").astype(int)
    for c in FEATURES:
        X[c] = d[c].astype(float) if c in d else np.nan
    return X


def fill_for_linear(X: pd.DataFrame, medians: pd.Series | None = None):
    med = X.median() if medians is None else medians
    return X.fillna(med).fillna(0.0), med


def linear_design(X: pd.DataFrame) -> pd.DataFrame:
    """線形回帰用の特徴 + 交互作用 (net と 位置・皆休・勝ち越しなど)。"""
    Z = X[["pos_a", "pos_c", "west", "wins", "losses", "absences", "draws", "net", "kk", "mk", "full_kyujo", "kyujo_any",
           "yusho", "jun_yusho", "sansho", "p1_net", "p2_net", "present_p1", "present_p2", "w3", "kadoban",
           "sanyaku_w3", "kosho_era", "n_strong_below", "n_leave_div", "d_cap", "age"]].copy()
    sc = 15.0 / X["sched"].clip(lower=1)
    Z["net_s"] = X["net"] * sc                              # 15日換算の勝ち越し幅
    Z["net_s2"] = Z["net_s"] ** 2
    Z["net_x_pos_a"] = Z["net_s"] * X["pos_a"] / 10.0
    Z["net_x_pos_c"] = Z["net_s"] * X["pos_c"] / 100.0
    Z["net_x_kk"] = Z["net_s"] * X["kk"]
    Z["net_x_kyujo"] = Z["net_s"] * X["kyujo_any"]
    Z["pos_a_x_kyujo"] = X["pos_a"] * X["full_kyujo"]
    Z["pos_a_x_mk"] = X["pos_a"] * X["mk"]
    Z["pos_a_x_kk"] = X["pos_a"] * X["kk"]
    Z["p1net_x_net"] = X["p1_net"].fillna(0) * Z["net_s"] / 10.0
    return Z


class Baseline:
    def __init__(self, kind: str):
        self.kind = kind
        self.slope: dict = {}

    def fit(self, X, y, groups=None):
        if self.kind == "net_fit":
            sc = 15.0 / X["sched"].clip(lower=1)
            x = (X["net"] * sc).to_numpy()
            self.slope = float((x * y).sum() / max((x * x).sum(), 1e-9))
        return self

    def predict(self, X):
        sc = 15.0 / X["sched"].clip(lower=1)
        if self.kind == "stay":
            return np.zeros(len(X))
        if self.kind == "net_half":
            return (0.5 * X["net"] * sc).to_numpy()
        if self.kind == "net_fit":
            return (self.slope * X["net"] * sc).to_numpy()
        raise ValueError(self.kind)


# 位置帯 (階級 index, 枚数の下限, 上限)。eras.REGIONS と同じ区切り
RS_REGIONS = [(0, 1, 99), (1, 1, 99), (2, 1, 99), (3, 1, 99), (4, 1, 5), (4, 6, 10), (4, 11, 99), (5, 1, 7), (5, 8, 99),
              (6, 1, 15), (6, 16, 40), (6, 41, 999), (7, 1, 30), (7, 31, 70), (7, 71, 999), (8, 1, 50), (8, 51, 100),
              (8, 101, 999), (9, 0, 999)]


def region_id(X) -> np.ndarray:
    cls = X["class_idx"].to_numpy()
    num = X["rank_number"].to_numpy()
    rid = np.full(len(X), -1)
    for i, (c, lo, hi) in enumerate(RS_REGIONS):
        rid[(cls == c) & (num >= lo) & (num <= hi)] = i
    return rid


class RegionSlope:
    """位置帯ごとの 切片+傾き (勝ち越し幅 net, 取組数で15日換算) を最小二乗で当てはめたベースライン。

    eras.slope_table と同じ位置帯。学習窓内の全遷移 (区分をまたぐ移動も含む) で当てはめる。
    """

    def fit(self, X, y, groups=None):
        sc = 15.0 / X["sched"].clip(lower=1)
        x = (X["net"] * sc).to_numpy()
        rid = region_id(X)
        self.coef = {}
        A = np.column_stack([np.ones(len(x)), x])
        self.glob = np.linalg.lstsq(A, y, rcond=None)[0]
        for r in np.unique(rid):
            m = rid == r
            if m.sum() >= 30 and x[m].std() > 0:
                self.coef[r] = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
        return self

    def predict(self, X):
        sc = 15.0 / X["sched"].clip(lower=1)
        x = (X["net"] * sc).to_numpy()
        rid = region_id(X)
        out = np.empty(len(x))
        for i in range(len(x)):
            b = self.coef.get(rid[i], self.glob)
            out[i] = b[0] + b[1] * x[i]
        return out


class Linear:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y, groups=None):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        Z = linear_design(X)
        Zf, self.med = fill_for_linear(Z)
        self.sc = StandardScaler().fit(Zf)
        self.m = Ridge(alpha=self.alpha).fit(self.sc.transform(Zf), y)
        self.cols = list(Z.columns)
        return self

    def predict(self, X):
        Zf, _ = fill_for_linear(linear_design(X), self.med)
        return self.m.predict(self.sc.transform(Zf))

    def coef(self):
        return dict(zip(self.cols, self.m.coef_ / np.where(self.sc.scale_ == 0, 1, self.sc.scale_)))


class LGBM:
    def __init__(self, n_estimators=160, lr=0.08, num_leaves=31, min_child=30, objective="l2"):
        self.kw = dict(n_estimators=n_estimators, learning_rate=lr, num_leaves=num_leaves, min_child_samples=min_child,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, objective=objective,
                       verbosity=-1, n_jobs=N_JOBS, random_state=0)

    def fit(self, X, y, groups=None):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(**self.kw).fit(X, y)
        self.cols = list(X.columns)
        return self

    def predict(self, X):
        return self.m.predict(X[self.cols])

    def importance(self):
        return dict(zip(self.cols, self.m.booster_.feature_importance("gain")))


class RF:
    def __init__(self, n_estimators=60, max_rows=40000, min_leaf=20, max_depth=14):
        self.kw = dict(n_estimators=n_estimators, min_samples_leaf=min_leaf, max_depth=max_depth, max_features=0.5,
                       n_jobs=N_JOBS, random_state=0)
        self.max_rows = max_rows

    def fit(self, X, y, groups=None):
        from sklearn.ensemble import RandomForestRegressor
        if len(X) > self.max_rows:
            idx = np.random.RandomState(0).choice(len(X), self.max_rows, replace=False)
            X, y = X.iloc[idx], y[idx]
        self.cols = list(X.columns)
        Xf = X.fillna(-999.0)
        self.m = RandomForestRegressor(**self.kw).fit(Xf, y)
        return self

    def predict(self, X):
        return self.m.predict(X[self.cols].fillna(-999.0))


def make(name: str):
    if name in ("stay", "net_half", "net_fit"):
        return Baseline(name)
    if name == "region_slope":
        return RegionSlope()
    if name == "linear":
        return Linear()
    if name == "lgbm":
        return LGBM()
    if name == "rf":
        return RF()
    raise ValueError(name)
