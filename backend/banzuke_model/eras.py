"""時代ごとの解釈可能なモデル: (1) 勝ち越し幅あたりの昇降 (半枚単位) の回帰係数、(2) GBDT の特徴量重要度。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M

# 階級内の位置帯 (枚数)。name, 階級, 枚数の下限, 上限
REGIONS = [
    ("Sanyaku (S/K)", ["Sekiwake", "Komusubi"], 1, 99), ("Maegashira 1-5", ["Maegashira"], 1, 5),
    ("Maegashira 6-10", ["Maegashira"], 6, 10), ("Maegashira 11+", ["Maegashira"], 11, 99),
    ("Juryo 1-7", ["Juryo"], 1, 7), ("Juryo 8+", ["Juryo"], 8, 99),
    ("Makushita 1-15", ["Makushita"], 1, 15), ("Makushita 16-40", ["Makushita"], 16, 40), ("Makushita 41+", ["Makushita"], 41, 999),
    ("Sandanme 1-30", ["Sandanme"], 1, 30), ("Sandanme 31-70", ["Sandanme"], 31, 70), ("Sandanme 71+", ["Sandanme"], 71, 999),
    ("Jonidan 1-50", ["Jonidan"], 1, 50), ("Jonidan 51-100", ["Jonidan"], 51, 100), ("Jonidan 101+", ["Jonidan"], 101, 999),
    ("Jonokuchi", ["Jonokuchi"], 0, 999),
]


def windows(tr: pd.DataFrame):
    """十年ごとの窓 (1960年代〜) と、5年ローリング窓 (1年刻み)。"""
    out = []
    years = tr.n_basho_id.str[:4].astype(int)
    for d in range(1960, 2030, 10):
        out.append((f"{d}s", d, d + 9))
    for y in range(1960, 2023):
        out.append((f"{y}-{y + 4}", y, y + 4))
    return out, years


def slope_table(tr: pd.DataFrame) -> list[dict]:
    """半枚 (0.5) あたりの昇降。目的変数 = d_c ÷ 0.5 (半枚単位)、説明変数 = 勝ち越し幅 net (W-L)。同じ階級に留まる遷移のみ。"""
    rows = []
    wins, years = windows(tr)
    same = tr[tr.division == tr.n_division]
    yr = same.n_basho_id.str[:4].astype(int)
    for label, lo, hi in wins:
        w = same[(yr >= lo) & (yr <= hi)]
        for rname, classes, a, b in REGIONS:
            r = w[w.rank_name.isin(classes) & w.rank_number.between(a, b)]
            if len(r) < 60 or r.net.std() == 0:
                continue
            x = r.net.to_numpy(float)
            y = (r.d_c / 0.5).to_numpy(float)
            X = np.column_stack([np.ones(len(x)), x])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            resid = y - X @ beta
            se = np.sqrt(resid.var(ddof=2) / ((x - x.mean()) ** 2).sum())
            rows.append({"window": label, "region": rname, "n": int(len(r)), "half_ranks_per_net_win": round(float(beta[1]), 3),
                         "se": round(float(se), 3), "intercept": round(float(beta[0]), 2),
                         "net_wins_sd": round(float(x.std()), 2)})
    return rows


def importance_table(tr: pd.DataFrame, groups=("SKM", "J", "Ms", "Sd"), top=10) -> list[dict]:
    """十年ごとに LightGBM を学習し (その十年の遷移のみ)、ゲイン重要度の上位特徴量を返す。"""
    X = M.prep(tr)
    y = tr.d_c.to_numpy()
    yr = tr.n_basho_id.str[:4].astype(int).to_numpy()
    rows = []
    for g in groups:
        gm = (tr.model_div == g).to_numpy()
        for d in range(1960, 2030, 10):
            m = gm & (yr >= d) & (yr <= d + 9) & ~np.isnan(y)
            if m.sum() < 500:
                continue
            mdl = M.LGBM(n_estimators=150, lr=0.08).fit(X[m], y[m])
            imp = pd.Series(mdl.importance())
            imp = imp / imp.sum()
            for f, v in imp.sort_values(ascending=False).head(top).items():
                rows.append({"group": g, "decade": f"{d}s", "feature": f, "gain_share": round(float(v), 4), "n": int(m.sum())})
    return rows
