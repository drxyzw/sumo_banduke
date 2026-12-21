"""遷移データセット: 1行 = 1力士の「場所 t -> 場所 t+1」。特徴量は場所 t の終了時点で分かる情報と、
次場所の番付が発表される前に公表されている情報 (各段の定員の変更、引退した力士の集合) だけ。
次場所の番付から取ってよいのは「載らなくなる力士 (引退) の集合」(n_leave_div, n_leave_mdiv, 昇進分類器の n_O_t / n_Y_t) と、
定員表から決まる定員の変化 (d_cap) だけで、次場所の各段の人数・横綱〜小結の枠の数・張出などは特徴量に使わない。

- 有効な場所の並び (basho.has_data=1) で隣り合う場所を t, t+1 とする。中止場所 (201103, 202005) は
  列に入らないので 201101->201105, 202003->202007 は連続した遷移として扱われる。
- 201105 (技量審査場所) も通常の場所として扱う。成績が 0-0-0 なのは八百長問題で引退した力士だけで (幕内の平均 W+L は約12.7)、
  この場所の成績は 201107 の番付に反映された。引退者は t+1 に載らないので継続者から自然に外れる。
- 両方の番付に載っている力士だけが対象。引退・離脱 (t+1 に載らない) と新規・再入幕など (t に載らない)
  は別に件数だけ数える。
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .positions import add_positions
from .structure import quota

EXCLUDED_T: set[str] = set()   # 除外する t (現在は無し。201105 は除外しない)
KOSHO_START, KOSHO_END = "197201", "200311"      # 公傷制度の期間 (大関は 198305 から)
KOSHO_OZEKI_START = "198305"
SEKITORI = ("Makuuchi", "Juryo")


COVID_CSV = Path(__file__).resolve().parent.parent / "covid_absences.csv"


def add_covid_hold(bz: pd.DataFrame, con, covid_csv: Path | None = None) -> pd.DataFrame:
    """新型コロナ関連の休場の特別扱い (covid_absences.csv)。番付編成には使う (昇降を据え置く) が、モデルの特徴量には入れない。

    covid_hold = 休場がコロナ関連 (csv に載っている) で、休場した時点で勝ち越しも負け越しも決まっていなかった力士。
    すなわち 勝ち < 勝ち越しに必要な数 かつ (負け − 休場開始日以降の不戦敗) < 必要な数 (関取 8、幕下以下 4)。
    決まっていた力士は通常の扱い。据え置かれた大関は、その場所を失敗に数えず、角番の状態もそのまま次の場所に引き継ぐ
    (o_fail_now_h, kadoban_h。既存の o_fail_now, kadoban は特徴量なので変えない)。
    """
    path = covid_csv or COVID_CSV
    cv = pd.read_csv(path, dtype={"basho_id": str}) if path.exists() else pd.DataFrame(columns=["basho_id", "rikishi_id", "start_day"])
    cv = cv[["basho_id", "rikishi_id", "start_day"]].rename(columns={"start_day": "covid_start"})
    cv["covid_abs"] = 1
    bz = bz.merge(cv.drop_duplicates(["basho_id", "rikishi_id"]), on=["basho_id", "rikishi_id"], how="left")
    bz["covid_abs"] = bz["covid_abs"].fillna(0).astype(int)
    # 不戦敗のうち、休場に伴うもの (休場開始日 start_day 以降) だけを引く。休場前に出場した日の不戦敗 (別の理由の欠場) は負けのまま数える
    fu = pd.read_sql("SELECT basho_id, rikishi_id, day FROM bout WHERE result='loss' AND fusen=1", con)
    fu = fu.merge(cv[["basho_id", "rikishi_id", "covid_start"]].drop_duplicates(["basho_id", "rikishi_id"]), on=["basho_id", "rikishi_id"])
    fu = fu[fu["day"] >= fu["covid_start"]].groupby(["basho_id", "rikishi_id"]).size().rename("fusen_loss").reset_index()
    bz = bz.merge(fu, on=["basho_id", "rikishi_id"], how="left")
    bz["fusen_loss"] = bz["fusen_loss"].fillna(0).astype(int)
    need = np.where(bz["is_sekitori"] == 1, 8, 4)
    bz["covid_hold"] = ((bz.covid_abs == 1) & (bz.wins < need) & ((bz.losses - bz.fusen_loss) < need)).astype(int)
    return bz


def add_hold_aware_ozeki(bz: pd.DataFrame) -> pd.DataFrame:
    """大関の失敗・角番を、コロナの据え置きを考慮して数え直す (o_fail_now_h, kadoban_h)。"""
    bz["o_fail_now_h"] = (bz["o_fail_now"] == 1) & (bz["covid_hold"] == 0)
    bz["o_fail_now_h"] = bz["o_fail_now_h"].astype(int)
    kad = {}
    out = np.zeros(len(bz), int)
    cols = ["rikishi_id", "bidx", "class_idx", "p1_class_idx", "p1_wins", "p1_full_kyujo", "kosho_ozeki_era"]
    sub = bz[bz.class_idx == 1].sort_values("bidx")
    hold_by = bz.set_index(["rikishi_id", "bidx"])["covid_hold"].to_dict()
    idx_pos = {i: n for n, i in enumerate(bz.index)}
    for i, r in zip(sub.index, sub[cols].itertuples(index=False)):
        if r.p1_class_idx != 1:
            k = 0
        elif hold_by.get((r.rikishi_id, r.bidx - 1), 0) == 1 and (r.rikishi_id, r.bidx - 1) in kad:
            k = kad[(r.rikishi_id, r.bidx - 1)]                  # 据え置かれた場所は失敗に数えない。前の状態を引き継ぐ
        else:
            k = int((r.p1_wins < 8) and not (r.kosho_ozeki_era == 1 and r.p1_full_kyujo == 1))
        kad[(r.rikishi_id, r.bidx)] = k
        out[idx_pos[i]] = k
    bz["kadoban_h"] = out
    return bz


def load_states(db: Path, raw: Path, covid_csv: Path | None = None) -> pd.DataFrame:
    """場所ごと・力士ごとの状態 (特徴量の元) を作る。ここでは遷移 (t+1) はまだ結び付けない。"""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    bz = pd.read_sql("SELECT * FROM banzuke", con)
    basho = pd.read_sql("SELECT basho_id FROM basho WHERE has_data=1 ORDER BY basho_id", con)
    master = pd.read_sql("SELECT rikishi_id, birth_date, debut, intai FROM rikishi", con)
    seq = basho["basho_id"].tolist()
    bz = bz[bz.basho_id.isin(seq)].copy()
    bz["bidx"] = bz.basho_id.map({b: i for i, b in enumerate(seq)})
    bz = add_positions(bz)

    # 取組数 (予定日数): 関取は15日。それ以外は場所・階級ごとの W+L+draws の上位 (90%点)
    bz["played"] = bz.wins + bz.losses + bz.draws
    q = bz.groupby(["basho_id", "division"])["played"].transform(lambda s: s.quantile(0.9))
    bz["sched"] = np.where(bz.division.isin(SEKITORI), 15, q.round()).astype(int)
    bz["net"] = bz.wins - bz.losses
    bz["kk"] = (bz.wins > bz.losses).astype(int)
    bz["mk"] = (bz.wins < bz.losses).astype(int)
    bz["full_kyujo"] = (bz.played == 0).astype(int)
    bz["kyujo_any"] = (bz.absences > 0).astype(int)
    bz["win_rate"] = bz.wins / bz.played.clip(lower=1)
    bz["is_sekitori"] = bz.division.isin(SEKITORI).astype(int)
    bz["year"] = bz.basho_id.str[:4].astype(int)
    bz["month"] = bz.basho_id.str[4:].astype(int)
    bz["kosho_era"] = ((bz.basho_id >= KOSHO_START) & (bz.basho_id <= KOSHO_END)).astype(int)
    bz["kosho_ozeki_era"] = ((bz.basho_id >= KOSHO_OZEKI_START) & (bz.basho_id <= KOSHO_END)).astype(int)

    # 優勝・三賞 (basho メタ)。優勝は自分の階級の優勝のみ。次点は 勝ち数 = 階級最多勝-1 かつ優勝でない者 (近似)
    yusho, prizes = [], []
    for b in seq:
        meta = json.load(gzip.open(raw / "basho" / f"{b}.json.gz", "rt"))
        for y in meta.get("yusho") or []:
            yusho.append((b, y["rikishiId"], y["type"]))
        for p in meta.get("specialPrizes") or []:
            prizes.append((b, p["rikishiId"], p["type"]))
    yu = pd.DataFrame(yusho, columns=["basho_id", "rikishi_id", "division"]).drop_duplicates()
    yu["yusho"] = 1
    bz = bz.merge(yu, on=["basho_id", "rikishi_id", "division"], how="left")
    bz["yusho"] = bz["yusho"].fillna(0).astype(int)
    mx = bz.groupby(["basho_id", "division"])["wins"].transform("max")
    # 次点 (近似): 優勝でなく、最多勝と同じ (決定戦の敗者) か 1 つ少ない勝ち星
    bz["jun_yusho"] = (((bz.wins == mx) | (bz.wins == mx - 1)) & (bz.yusho == 0) & (bz.played > 0)).astype(int)
    pz = pd.DataFrame(prizes, columns=["basho_id", "rikishi_id", "ptype"])
    for col, t in (("shukun", "Shukun-sho"), ("kanto", "Kanto-sho"), ("gino", "Gino-sho")):
        cnt = pz[pz.ptype == t].groupby(["basho_id", "rikishi_id"]).size().rename(col).reset_index()
        bz = bz.merge(cnt, on=["basho_id", "rikishi_id"], how="left")
        bz[col] = bz[col].fillna(0).astype(int)
    bz["sansho"] = bz.shukun + bz.kanto + bz.gino

    # 年齢・キャリア
    bz = bz.merge(master, on="rikishi_id", how="left")
    bdate = pd.to_datetime(bz.basho_id + "15", format="%Y%m%d")
    bz["age"] = (bdate - pd.to_datetime(bz.birth_date, errors="coerce")).dt.days / 365.25
    d = bz.debut.where(bz.debut.fillna("").str.fullmatch(r"\d{6}"))
    bz["career_basho"] = ((bz.year * 12 + bz.month) - (d.str[:4].astype(float) * 12 + d.str[4:].astype(float))) / 2
    bz["n_seen"] = bz.sort_values("bidx").groupby("rikishi_id").cumcount() + 1  # 1958以降に載った回数 (左側打ち切り)
    bz = bz.drop(columns=["birth_date", "debut"])      # intai (引退日) は retire_known の計算 (build_transitions) まで残す

    # 過去の場所 (直近1〜2場所と、連続する直前場所のみ。間が空いたら NaN)
    base = bz[["rikishi_id", "bidx", "division", "model_div", "class_idx", "rank_number", "pos_b", "pos_c", "wins", "losses",
               "absences", "net", "full_kyujo", "yusho", "sansho", "mk"]]
    for k in (1, 2):
        p = base.copy()
        p["bidx"] = p["bidx"] + k
        p.columns = ["rikishi_id", "bidx"] + [f"p{k}_{c}" for c in p.columns[2:]]
        bz = bz.merge(p, on=["rikishi_id", "bidx"], how="left")
    # 3場所の合計勝ち数 (連続して載っている場合のみ)、三役・大関での勝ち数
    bz["w3"] = bz.wins + bz.p1_wins + bz.p2_wins
    bz["net3"] = bz.net + bz.p1_net + bz.p2_net
    for k, pre in ((0, ""), (1, "p1_"), (2, "p2_")):
        cls = bz["class_idx"] if k == 0 else bz[f"p{k}_class_idx"]
        w = bz["wins"] if k == 0 else bz[f"p{k}_wins"]
        bz[f"_sk{k}"] = np.where(cls.between(1, 3), w, 0.0)          # 大関〜小結 (横綱は含めない)
        bz[f"_skn{k}"] = np.where(cls.between(1, 3), 1, 0)
        bz[f"_sk{k}"] = bz[f"_sk{k}"].fillna(0)
    bz["sanyaku_w3"] = bz[["_sk0", "_sk1", "_sk2"]].sum(axis=1)
    bz["sanyaku_n3"] = bz[["_skn0", "_skn1", "_skn2"]].sum(axis=1)
    bz = bz.drop(columns=[c for c in bz.columns if c.startswith("_sk")])
    bz["present_p1"] = bz.p1_wins.notna().astype(int)
    bz["present_p2"] = bz.p2_wins.notna().astype(int)
    # 大関の角番: 大関で、前場所も大関で負け越し (関取で8勝未満) または全休。公傷期は全休を負け越しとみなさない (近似)
    o_prev_fail = (bz.p1_class_idx == 1) & ((bz.p1_wins < 8) & ~((bz.kosho_ozeki_era == 1) & (bz.p1_full_kyujo == 1)))
    bz["kadoban"] = ((bz.class_idx == 1) & o_prev_fail).astype(int)
    # 旧制度 (〜1969年5月場所) の「3場所連続負け越し」用: 2場所前も大関で失敗 (p2 は連続して載っている場合のみ。中止場所はbidxに無いので飛ばされる)
    o_p2_fail = (bz.p2_class_idx == 1) & ((bz.p2_wins < 8) & ~((bz.kosho_ozeki_era == 1) & (bz.p2_full_kyujo == 1)))
    bz["kadoban2"] = ((bz.kadoban == 1) & o_p2_fail).astype(int)
    bz["o_fail_now"] = ((bz.class_idx == 1) & (bz.wins < 8) & ~((bz.kosho_ozeki_era == 1) & (bz.full_kyujo == 1))).astype(int)
    bz = add_covid_hold(bz, con, covid_csv)
    con.close()
    bz = bz.sort_values(["bidx", "banzuke_order"]).reset_index(drop=True)
    return add_hold_aware_ozeki(bz)


def add_context(bz: pd.DataFrame, next_present: pd.Series) -> pd.DataFrame:
    """場所 t の区分に関する文脈特徴。next_present: 各行が t+1 にも載っているか (bool)。

    n_leave_div / n_leave_mdiv は「次場所の番付の前に引退が公表されている力士」(retire_known) の数だけを数える。
    番付外への転落 (引退の発表が無いまま次場所に載らない力士) は番付編成での決定なので数えない。
    """
    bz = bz.copy()
    bz["has_next"] = next_present.values
    g = bz.groupby(["bidx", "division"])
    bz["n_div_t"] = g["rikishi_id"].transform("size")
    bz["n_leave_div"] = g["retire_known"].transform("sum")
    gm = bz.groupby(["bidx", "model_div"])
    bz["n_mdiv_t"] = gm["rikishi_id"].transform("size")
    bz["n_leave_mdiv"] = gm["retire_known"].transform("sum")
    # 下の階級の上位10レベルで好成績 (勝ち越し幅が大きい) の人数 = 昇進圧力
    strong = (bz.net >= (0.35 * bz.sched).round()) & (bz.wins > bz.losses)
    top = bz.groupby(["bidx", "division"])["pos_b"].transform(lambda s: s.rank(method="dense", ascending=False)) <= 20  # 上位10枚=20枠
    cnt = bz[strong & top].groupby(["bidx", "division"]).size().rename("n_strong_top").reset_index()
    below = {"Makuuchi": "Juryo", "Juryo": "Makushita", "Makushita": "Sandanme", "Sandanme": "Jonidan", "Jonidan": "Jonokuchi"}
    cnt["division"] = cnt["division"].map({v: k for k, v in below.items()})  # 下の階級の人数を上の階級にひも付ける
    cnt = cnt.dropna()
    bz = bz.merge(cnt, on=["bidx", "division"], how="left")
    bz["n_strong_below"] = bz["n_strong_top"].fillna(0)
    return bz.drop(columns=["n_strong_top"])


def build_transitions(db: Path, raw: Path, covid_csv: Path | None = None):
    """遷移データセットと件数の内訳を返す。 (transitions DataFrame, states DataFrame, counts dict)"""
    st = load_states(db, raw, covid_csv)
    nxt_cols = ["rikishi_id", "bidx", "basho_id", "division", "model_div", "rank_name", "rank_number", "side", "pos_a",
                "pos_b", "pos_c", "banzuke_order", "wins", "losses", "tsukedashi"]
    nx = st[nxt_cols].copy()
    nx["bidx"] = nx["bidx"] - 1
    nx.columns = ["rikishi_id", "bidx"] + [f"n_{c}" for c in nxt_cols[2:]]
    last = st.bidx.max()
    st = st.merge(nx, on=["rikishi_id", "bidx"], how="left")
    has_next = st.n_basho_id.notna()
    # 次の場所の番付が発表される前に引退が分かっている力士: 引退日 (intai) が次場所の初日の月より前。
    # 引退日は月初に丸められており、次場所と同じ月の引退は番付の発表後かもしれないので「公表済み」とは数えない。
    seq_ids = sorted(st.basho_id.unique())
    nxt_of = dict(zip(seq_ids[:-1], seq_ids[1:]))
    nb_start = pd.to_datetime(st.basho_id.map(nxt_of).fillna("999912") + "01", format="%Y%m%d", errors="coerce")
    st["leaver"] = (~has_next) & (st.bidx < last)
    st["retire_known"] = (st["leaver"] & (pd.to_datetime(st["intai"], errors="coerce") < nb_start)).astype(int)
    st = st.drop(columns=["intai"])
    st = add_context(st, has_next | (st.bidx == last))
    # 次場所の定員の変化 (定員は事前に発表されるので使える): 場所 t の段の定員 → 次場所の定員。定員が一定でない段・時期は 0
    seq = sorted(st.basho_id.unique())
    nxt_id = dict(zip(seq[:-1], seq[1:]))
    qd = []
    for (b, d) in st[["basho_id", "division"]].drop_duplicates().itertuples(index=False):
        q0, q1 = quota(b, d), quota(nxt_id.get(b, b), d)
        qd.append((b, d, (q1 - q0) if (q0 is not None and q1 is not None) else 0))
    st = st.merge(pd.DataFrame(qd, columns=["basho_id", "division", "d_cap"]), on=["basho_id", "division"], how="left")

    trans = st[has_next & ~st.basho_id.isin(EXCLUDED_T)].copy()
    for s in ("a", "b", "c"):
        trans[f"d_{s}"] = trans[f"n_pos_{s}"] - trans[f"pos_{s}"]
    trans.loc[trans.model_div != trans.n_model_div, "d_a"] = np.nan  # 区分をまたぐ移動は a 尺度では定義できない
    trans["next_div_changed"] = (trans.division != trans.n_division).astype(int)

    # 件数の内訳
    seen_before = {}
    first_seen = st.groupby("rikishi_id").bidx.min()
    nxt_rows = st[st.bidx > 0]
    prev_present = st[["rikishi_id", "bidx"]].assign(bidx=lambda d: d.bidx + 1).assign(_p=1)
    nxt_rows = nxt_rows.merge(prev_present, on=["rikishi_id", "bidx"], how="left")
    new_rows = nxt_rows[nxt_rows._p.isna()]
    counts = {
        "banzuke_rows": int(len(st)),
        "transitions_possible_t": int((st.bidx < last).sum()),
        "continuing (t and t+1)": int(has_next.sum()),
        "dataset rows": int(len(trans)),
        "leaving (in t, not in t+1)": int(((~has_next) & (st.bidx < last)).sum()),
        "  of which retirement known before the t+1 banzuke (intai earlier than t+1 basho month)": int(st.retire_known.sum()),
        "  of which not announced (dropped off the banzuke / retired later)": int((st.leaver & (st.retire_known == 0)).sum()),
        "entering rows (in t+1, not in t)": int(len(new_rows)),
        "  of which tsukedashi": int((new_rows.tsukedashi == 1).sum()),
        "  of which re-entering (appeared earlier)": int((new_rows.bidx > new_rows.rikishi_id.map(first_seen)).sum()),
        "  of which first appearance (not tsukedashi)": int(((new_rows.bidx == new_rows.rikishi_id.map(first_seen)) & (new_rows.tsukedashi == 0)).sum()),
    }
    return trans.reset_index(drop=True), st, counts
