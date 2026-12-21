"""次場所 (t+1) の番付の「枠の構造」(各階級の枠の数と 地位・枚数・東西 の並び) を、場所 t までの情報だけで予測する。

使ってよい情報 (これ以外の次場所の情報は使わない):
  - 場所 t までの番付・成績
  - 事前に公表される情報: 各段の定員 (幕内・十両・幕下・三段目の公式の定員)、新しく番付に載る力士 (新弟子・付出・再入門・番付外からの復帰)、
    次場所の番付の前に引退が公表されている力士 (rikishi.intai が次場所の月より前)。
    データの出どころが次場所の番付しか無いので、「新しく載る力士」の集合と位置だけは次場所の番付から取る近似を使う
    (新しく載る力士は次場所の実際の位置に置いたままにする: 付出の位置は事前に発表され、新序は一番下に載るため)。
  - 引退の発表が無いのに次場所の番付に載らない力士 (番付外への転落) は番付編成での決定なので既知として扱わない。
    場所 t までの記録だけから当てはめた簡単なルール (dropoff_rule) で予想し、予想が外れた力士も枠の予想の中では席を占める。
予想するもの: 横綱・大関・関脇・小結の数 (昇進・陥落・引退の予想から)、前頭の数 (幕内の定員から引く)、
  序二段・序ノ口の人数 (載る力士の総数から)。張出は「その階級に枠が増える」ことで表し、東西の並び (1東, 1西, 2東, 2西 ...) で作る。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .positions import CLASS_IDX, MODEL_DIV_OF_CLASS

# 各段の公式の定員表。(適用開始の場所, 幕内, 十両, 幕下, 三段目)。None = その時期は定員が一定でない (場所 t の人数をそのまま使う)。
# 数字は上限 (「以内」) で、実際の人数は少ないことがある。定員の変更は事前に発表されるので、次場所の定員は予想の時点で分かる情報として扱う。
# 出典 (場所の人数から決めたのではなく、公表された定員と変更時期。model_results.md に出典を書いた):
#   幕内・十両: 日本語 Wikipedia「番付」の場所別の表 (1964年1月 40・36、1967年5月 34・26、1972年1月 幕内は毎場所変動 35〜37人 (上限37)、1973年9月 36、1979年7月 毎場所変動 35〜38人 (上限38)、1984年1月 38、1991年1月 40、2004年1月 42・28)。公式文書そのものではなく、この表の整理を根拠にしている
#   幕下: 1967年5月場所から 120 (日本語 Wikipedia 「幕下」)  三段目: 1967年5月 200、1970年9月 160、1976年5月 180、1984年1月 200、2022年5月 180、2025年1月 160 (日本語 Wikipedia 「三段目」)
QUOTA_TABLE: list[tuple[str, int | None, int | None, int | None, int | None]] = [
    ("195801", None, None, None, None),
    ("196501", 40, 36, None, None),
    ("196705", 34, 26, 120, 200),
    ("197009", 34, 26, 120, 160),
    ("197201", 37, 26, 120, 160),       # 幕内は「毎場所変動 (35〜37人)」(Wikipedia「番付」) なので、上限の 37
    ("197309", 36, 26, 120, 160),
    ("197605", 36, 26, 120, 180),
    ("197907", 38, 26, 120, 180),       # 幕内は「毎場所変動 (35〜38人)」なので、上限の 38
    ("198401", 38, 26, 120, 200),
    ("199101", 40, 26, 120, 200),
    ("200401", 42, 28, 120, 200),
    ("202205", 42, 28, 120, 180),
    ("202501", 42, 28, 120, 160),
]
QUOTA_DIVS = ["Makuuchi", "Juryo", "Makushita", "Sandanme"]
DIV_ORDER = ["Makuuchi", "Juryo", "Makushita", "Sandanme", "Jonidan", "Jonokuchi"]
SIDES = ("East", "West")
HIST_WINDOW = 24          # 序ノ口の人数の予想式を当てはめる、直近の場所数


def quota(basho: str, division: str) -> int | None:
    """場所 basho の各段の定員 (None = 一定でない)。"""
    row = QUOTA_TABLE[0]
    for r in QUOTA_TABLE:
        if r[0] <= basho:
            row = r
    return {"Makuuchi": row[1], "Juryo": row[2], "Makushita": row[3], "Sandanme": row[4]}.get(division)


def side_seq(k: int) -> list[tuple[int, str]]:
    """k 枠の (枚数, 東西): 1東, 1西, 2東, 2西, ... 奇数なら最後は東。"""
    return [(i // 2 + 1, SIDES[i % 2]) for i in range(k)]


# 関脇・小結の枠の数の決め方の候補。場所 t までの過去の場所で一番よく当たった候補を、次場所の予想に使う (sanyaku_rule_choose)。
S_KTHR, S_MTHR, S_MRANK = (10, 11, 12, 99), (11, 12, 13, 99), (3, 4, 6)       # 99 = その項を使わない
S_CANDS = sorted([(kt, mt, mr) for kt in S_KTHR for mt in S_MTHR for mr in (S_MRANK if mt < 99 else (3,))],
                 key=lambda c: (c[0] < 99) + (c[1] < 99))          # 項の少ない (簡単な) 候補を先に
K_CANDS = ("const2", "kk-1", "kk")
MIN_RULE_HIST = 24        # 候補を選ぶのに必要な過去の場所数 (足りなければ 2枠固定)


def sanyaku_features(cont: pd.DataFrame, grp: np.ndarray, status_mode: str, use_hold: bool = False) -> dict[str, int]:
    """関脇・小結の枠の数を決めるための、場所 t の結果の人数の集計 (昇進する者を除く)。

    use_hold=True (次場所の予想) のときは、新型コロナ関連の休場で据え置かれた関脇・小結 (covid_hold) を、陥落でなく勝ち越し並みに数える。
    過去の場所から枠の決め方を選ぶ履歴 (sanyaku_history) は use_hold=False のまま (据え置きの無い場所の予想を変えないため)。
    """
    cls = cont["class_idx"].to_numpy()
    w = cont["wins"].to_numpy()
    held = (cont["covid_hold"].fillna(0).to_numpy() == 1) if (use_hold and "covid_hold" in cont.columns) else np.zeros(len(cont), bool)
    num = cont["rank_number"].fillna(1).to_numpy()
    if status_mode == "none":
        n_y, n_o = int((cls == 0).sum()), int((cls == 1).sum())
        promoted = np.zeros(len(cls), bool)
        dem = 0
    else:
        n_y, n_o = int((grp == 0).sum()), int((grp == 1).sum())
        promoted = (grp < 2) & (cls >= 2)
        dem = int(((cls == 1) & (grp == 2)).sum())
    f = {"n_y": n_y, "n_o": n_o, "dem": dem,
         "s_kk": int(((cls == 2) & ((w >= 8) | held) & ~promoted).sum()), "k_kk": int(((cls == 3) & ((w >= 8) | held) & ~promoted).sum())}
    for kt in S_KTHR[:-1]:
        f[f"k{kt}"] = int(((cls == 3) & (w >= kt) & ~promoted).sum())
    for mt in S_MTHR[:-1]:
        for mr in S_MRANK:
            f[f"m{mt}_{mr}"] = int(((cls == 4) & (num <= mr) & (w >= mt) & ~promoted).sum())
    return f


def _s_pred(f, cand):
    kt, mt, mr = cand
    return np.maximum(2, f["s_kk"] + f["dem"] + (f[f"k{kt}"] if kt < 99 else 0) + (f[f"m{mt}_{mr}"] if mt < 99 else 0))


def _k_pred(f, cand):
    return np.maximum(2, f["k_kk"] - (1 if cand == "kk-1" else 0)) if cand != "const2" else np.full(len(f["k_kk"]), 2)


def sanyaku_history(tr: pd.DataFrame, st: pd.DataFrame, rule_grp: np.ndarray) -> pd.DataFrame:
    """過去の場所ごとの sanyaku_features (地位ルール rules の昇進・陥落を使う) と、その場所の実際の関脇・小結の数。index = 次場所。"""
    n = st[st.class_idx.isin([2, 3])].groupby(["basho_id", "class_idx"]).size().unstack(fill_value=0).rename(columns={2: "act_S", 3: "act_K"})
    rows = {}
    for tb, idx in tr.groupby("n_basho_id").indices.items():
        if tb in n.index:
            rows[tb] = {**sanyaku_features(tr.iloc[idx], rule_grp[idx], "rules"), "act_S": int(n.loc[tb, "act_S"]), "act_K": int(n.loc[tb, "act_K"])}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def sanyaku_rule_choose(hist: pd.DataFrame, basho: str):
    """次場所 basho より前の場所だけで、関脇・小結の枠の数の候補のうち一番当たった (完全一致) ものを選ぶ。同率なら前の候補 (簡単な方) を残す。"""
    h = hist[hist.index < basho]
    if len(h) < MIN_RULE_HIST:
        return (99, 99, 3), "const2"
    f = {k: h[k].to_numpy() for k in h.columns}
    bs = max(S_CANDS, key=lambda c: (np.mean(_s_pred(f, c) == f["act_S"]), -S_CANDS.index(c)))
    bk = max(K_CANDS, key=lambda c: (np.mean(_k_pred(f, c) == f["act_K"]), -K_CANDS.index(c)))
    return bs, bk


def sanyaku_counts(cont: pd.DataFrame, grp: np.ndarray, status_mode: str, rule=None) -> dict[str, int]:
    """横綱・大関・関脇・小結の枠の数を、場所 t の結果と地位ルール (昇進・陥落) から予想する。

    cont: 次場所に載る見込みの力士 (場所 t の成績の行)。grp: 順位群 (0=横綱群, 1=大関群, 2=その他)。status_mode='none' なら昇進・陥落は考えない。
    - 横綱 = 横綱群の人数、大関 = 大関群の人数 (引退が公表されている力士は含まれないので自動的に除かれる)。
    - 関脇 = 最低2枠。場所 t に関脇で勝ち越した者 (昇進者を除く) + 大関から陥落する者 + 小結・前頭上位の好成績者、が2を超えれば増える。
      好成績者のしきい値 (小結の勝ち数、前頭の枚数と勝ち数) は、過去の場所で一番当たった組み合わせを選ぶ (sanyaku_rule_choose)。
    - 小結 = 最低2枠 (または 小結の勝ち越し者の数 (−1)。過去の場所で 2枠固定より当たった場合だけ)。
    rule = (関脇の候補, 小結の候補)。None なら 関脇・小結とも 2枠固定。
    """
    f = sanyaku_features(cont, grp, status_mode, use_hold=(status_mode != "none"))
    (sc, kc) = rule if rule is not None else ((99, 99, 3), "const2")
    fa = {k: np.array([v]) for k, v in f.items()}
    return {"Yokozuna": f["n_y"], "Ozeki": f["n_o"], "Sekiwake": int(_s_pred(fa, sc)[0]),
            "Komusubi": int(2 if kc == "const2" else _k_pred({"k_kk": fa["k_kk"]}, kc)[0])}


# ---- 番付外への転落 (引退の発表が無いのに次場所の番付に載らない力士) の予想 ----
DROP_MIN_N = 30


def _dkey(division: pd.Series, played: pd.Series) -> pd.Series:
    return division.astype(str) + "|" + played.clip(upper=2).astype(int).astype(str)


def dropoff_history(st: pd.DataFrame) -> pd.DataFrame:
    """場所 t ごと・(段, 出場した取組の数 0/1/2以上) ごとの、引退が公表されていない力士の人数 n と、次場所に載らなかった人数 k。"""
    t = st[(st.retire_known == 0) & (st.bidx < st.bidx.max())]
    d = pd.DataFrame({"basho_id": t.basho_id, "key": _dkey(t.division, t.played), "k": t.leaver.astype(int)})
    return d.groupby(["basho_id", "key"]).agg(n=("k", "size"), k=("k", "sum")).reset_index()


def predict_dropoff(t_rows: pd.DataFrame, hist: pd.DataFrame, t_basho: str) -> np.ndarray:
    """場所 t の力士ごとに、次場所に載らない (番付外へ転落する) と予想するか。

    過去の場所 (t より前) で、同じ (段, 出場した取組の数) の力士のうち次場所に載らなかった割合が 0.5 以上なら転落と予想する
    (実際には、序ノ口で全休した力士の約半数が該当する)。人数が少ない区分は予想しない。
    """
    h = hist[hist.basho_id < t_basho].groupby("key")[["n", "k"]].sum()
    rate = (h["k"] / h["n"]).where(h["n"] >= DROP_MIN_N, 0.0)
    r = _dkey(t_rows["division"], t_rows["played"]).map(rate).fillna(0.0).to_numpy()
    return (r >= 0.5) & (t_rows["retire_known"].to_numpy() == 0)


def jonokuchi_history(tr: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """場所ごとの 序ノ口の人数 (jk)、その場所の 序二段+序ノ口 の人数 (rest)、新しく序ノ口に載った人数 (ent)、
    前場所に序ノ口で、引退が公表されていない力士の数 (start)。index = 場所 (序ノ口の人数の予想式を過去の場所から当てはめるための表)。"""
    n = st.groupby(["basho_id", "division"]).size().unstack(fill_value=0)
    end = tr[tr.n_division == "Jonokuchi"].groupby("n_basho_id").size()           # 前場所から続けて載った人のうち、その場所に序ノ口の人
    seq = sorted(st.basho_id.unique())
    nxt = dict(zip(seq[:-1], seq[1:]))
    t = st[(st.division == "Jonokuchi") & (st.retire_known == 0) & (st.bidx < st.bidx.max())]
    start = t.groupby(t.basho_id.map(nxt)).size()
    h = pd.DataFrame({"jk": n["Jonokuchi"], "rest": n["Jonokuchi"] + n["Jonidan"], "start": start})
    h["ent"] = h["jk"] - end.reindex(h.index)
    return h.dropna().sort_index()


def jonokuchi_size(hist: pd.DataFrame, basho: str, rest: int, ent: int, start: int) -> int:
    """序ノ口の人数 = 直近 HIST_WINDOW 場所で当てはめた 1次式 (序二段+序ノ口の人数, 新しく序ノ口に載る人数, 前場所の序ノ口の継続者数)。

    履歴が少ないときは、新しく載る人数 + 継続者数 × 0.75。結果は [新しく載る人数, 序二段+序ノ口の人数] の範囲に収める。
    """
    h = hist[hist.index < basho].tail(HIST_WINDOW)
    if len(h) >= 12:
        X = np.column_stack([np.ones(len(h)), h["rest"], h["ent"], h["start"]])
        beta = np.linalg.lstsq(X, h["jk"].to_numpy(float), rcond=None)[0]
        v = float(beta @ np.array([1.0, rest, ent, start]))
    else:
        v = ent + 0.75 * start
    return int(min(max(round(v), ent), rest))


def division_sizes(basho: str, t_sizes: dict[str, int], counts: dict[str, int], n_cont: int, entrants: pd.DataFrame,
                   n_cont_jk_t: int, hist: pd.DataFrame) -> dict[str, int]:    # n_cont = 次場所に載る見込みの力士の数
    """各段の人数を予想する。

    幕内・十両・幕下・三段目は定員表 (無ければ場所 t の人数)。序二段+序ノ口 = 載る力士の総数 - 上の段の合計。
    序ノ口 = `jonokuchi_size` (過去の場所から当てはめた式)。新しく載る力士の人数が枠より多い段は枠を広げる。
    """
    ent_n = entrants.groupby("division").size().to_dict() if len(entrants) else {}
    total = n_cont + int(len(entrants))
    sz: dict[str, int] = {}
    for d in QUOTA_DIVS:
        q = quota(basho, d)
        sz[d] = int(q if q is not None else t_sizes.get(d, 0))
        sz[d] = max(sz[d], int(ent_n.get(d, 0)))
    n_top = counts["Yokozuna"] + counts["Ozeki"] + counts["Sekiwake"] + counts["Komusubi"]
    sz["Makuuchi"] = max(sz["Makuuchi"], n_top + 1)
    rest = total - sum(sz[d] for d in QUOTA_DIVS)
    if rest < 0:                      # 総数が定員の合計に満たない (想定外): 三段目を縮める
        sz["Sandanme"] = max(sz["Sandanme"] + rest, 0)
        rest = total - sum(sz[d] for d in QUOTA_DIVS)
    jk = jonokuchi_size(hist, basho, rest, int(ent_n.get("Jonokuchi", 0)), n_cont_jk_t)
    sz["Jonokuchi"] = jk
    sz["Jonidan"] = rest - jk
    if sz["Jonidan"] < int(ent_n.get("Jonidan", 0)):      # 序二段に載る人 (再入門など) の枠が足りないとき
        sz["Jonidan"] = int(ent_n.get("Jonidan", 0))
        sz["Jonokuchi"] = max(rest - sz["Jonidan"], int(ent_n.get("Jonokuchi", 0)))
    return sz


def build_structure(basho: str, t_sizes: dict[str, int], cont: pd.DataFrame, grp: np.ndarray, status_mode: str,
                    entrants: pd.DataFrame, hist: pd.DataFrame, rule=None, n_jk_start: int | None = None) -> pd.DataFrame:
    """予想した枠の表 (上から順、banzuke_order=1..N) を返す。

    列: division, rank_name, rank_number, side, class_idx, model_div, banzuke_order, rikishi_id (新しく載る力士が置かれた枠だけ値あり、他は NaN)。
    entrants: 次場所の番付のうち場所 t に載っていない力士の行 (division, banzuke_order, rikishi_id を持つ)。実際の位置に置く近似:
    序ノ口は一番下から数えた位置、他の段は上から数えた位置 (枠が足りなければ一番下)。
    """
    counts = sanyaku_counts(cont, grp, status_mode, rule)
    n_cont_jk_t = int((cont["division"] == "Jonokuchi").sum()) if n_jk_start is None else n_jk_start
    sz = division_sizes(basho, t_sizes, counts, len(cont), entrants, n_cont_jk_t, hist)
    counts["Maegashira"] = sz["Makuuchi"] - sum(counts[c] for c in ("Yokozuna", "Ozeki", "Sekiwake", "Komusubi"))
    rows = []
    for cname in ("Yokozuna", "Ozeki", "Sekiwake", "Komusubi", "Maegashira"):
        for n, s in side_seq(counts[cname]):
            rows.append(("Makuuchi", cname, n, s))
    for d in DIV_ORDER[1:]:
        for n, s in side_seq(sz[d]):
            rows.append((d, d, n, s))
    out = pd.DataFrame(rows, columns=["division", "rank_name", "rank_number", "side"])
    out["class_idx"] = out["rank_name"].map(CLASS_IDX)
    out["model_div"] = out["rank_name"].map(MODEL_DIV_OF_CLASS)
    out["banzuke_order"] = np.arange(1, len(out) + 1)
    out["rikishi_id"] = np.nan
    # 新しく載る力士を置く
    col = out.columns.get_loc("rikishi_id")
    for d, g in entrants.groupby("division"):
        idx0 = int(np.flatnonzero((out.division == d).to_numpy())[0])
        n_d = sz[d]
        step = -1 if d == "Jonokuchi" else 1
        used: set[int] = set()
        for r in g.sort_values("banzuke_order").itertuples():
            pos = n_d - 1 - int(r.from_bottom) if d == "Jonokuchi" else int(r.from_top)
            pos = min(max(pos, 0), n_d - 1)
            while pos in used and 0 <= pos + step < n_d:
                pos += step
            while pos in used:                # 端に着いたら反対向きに探す
                pos -= step
            used.add(pos)
            out.iat[idx0 + pos, col] = r.rikishi_id
    return out


def entrants_of(slots_actual: pd.DataFrame, cont_ids: set) -> pd.DataFrame:
    """次場所の実際の番付から、場所 t に載っていない力士 (新弟子・付出・再入門・復帰) の行を取り出す。

    from_top / from_bottom = 実際の次場所のその段の中での、上から / 下からの順位 (0始まり)。
    """
    s = slots_actual.sort_values("banzuke_order").copy()
    s["from_top"] = s.groupby("division").cumcount()
    s["from_bottom"] = s.groupby("division")["division"].transform("size") - 1 - s["from_top"]
    return s[~s["rikishi_id"].isin(cont_ids)][["rikishi_id", "division", "banzuke_order", "from_top", "from_bottom"]]


def slot_counts(struct: pd.DataFrame) -> dict[str, int]:
    """予想または実際の枠の表から、階級ごとの枠の数と段ごとの人数を数える。"""
    c = struct.groupby("rank_name").size().to_dict()
    c.update({f"n_{d}": int(n) for d, n in struct.groupby("division").size().items()})
    return c
