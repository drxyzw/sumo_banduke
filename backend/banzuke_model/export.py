"""ダッシュボード (frontend/) 用のデータを書き出す。

`python -m banzuke_model export-dashboard --out ../frontend/data`。evaluate が保存した予測 (preds_*.npz) から、
地位ルール rules の割り当て結果を作り直して集計する (再学習はしない)。出力は小さな CSV/JSON で、リポジトリにコミットする。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data.enrich import _jp_shikona_from_master

from .evaluate import assess, slot_count_accuracy, slot_count_table, summarize
from .kana import romaji_to_katakana
from .metrics import DIV_IDX, decade_of, kappa_unweighted, movement_categories, weighted_kappa_tables
from .status import rule_ozeki_demoted, rule_promote_ozeki, rule_promote_yokozuna

MODELS = ["stay", "net_half", "net_fit", "region_slope", "linear", "lgbm", "rf"]
CONFIGS = {"all": ("main_b", "拡張窓 (過去すべて)"), "r10": ("roll10_b", "直近10年窓")}
DIVS = ["Makuuchi", "Juryo", "Makushita", "Sandanme", "Jonidan", "Jonokuchi"]
CLASS_CODE = {"Yokozuna": "Y", "Ozeki": "O", "Sekiwake": "S", "Komusubi": "K", "Maegashira": "M", "Juryo": "J", "Makushita": "Ms",
              "Sandanme": "Sd", "Jonidan": "Jd", "Jonokuchi": "Jk"}
START = "196501"


def _code(name, number, side) -> str:
    n = 1 if pd.isna(number) else int(number)
    return f"{CLASS_CODE.get(name, '?')}{n}{'W' if side == 'West' else 'E'}"


def _r(x, nd=4):
    return None if pd.isna(x) else round(float(x), nd)


def metric_rows(res: pd.DataFrame, config: str) -> list[dict]:
    """階級 × 年代 × モデルの指標 (全期間・全階級を含む)。完全一致/±1/MAE/QWK は実際の次場所の階級別、κ は場所 t の階級別。"""
    t_res = res                      # 昇降の κ は場所 t の階級 (res の division) で集計するので元のまま取っておく
    r = res.copy()
    r["decade"] = decade_of(r["n_basho_id"])
    r["division"] = r["n_division"]
    out: dict[tuple, dict] = {}

    def put(model, div, dec, **kw):
        out.setdefault((model, div, dec), {"config": config, "model": model, "division": div, "decade": dec}).update(kw)

    # 完全一致・±1・MAE
    for by, divcol, deccol in ((["model", "division", "decade"], True, True), (["model", "division"], True, False),
                                (["model", "decade"], False, True), (["model"], False, False)):
        s = summarize(r, by)
        for _, x in s.iterrows():
            put(x["model"], x["division"] if divcol else "all", x["decade"] if deccol else "all",
                n=int(x["n"]), exact=_r(x["exact_slot"]), w1=_r(x["within1"]), mae=_r(x["mae"], 3))
    # QWK (階級内、場所ごとの平均) と番付全体
    wk = weighted_kappa_tables(r)
    for _, x in wk["division_decade_mean"].iterrows():
        put(x["model"], x["division"], x["decade"], qwk=_r(x["qwk"]), lwk=_r(x["lwk"]))
    for _, x in wk["division_mean"].iterrows():
        put(x["model"], x["division"], "all", qwk=_r(x["qwk"]), lwk=_r(x["lwk"]))
    for _, x in wk["whole_decade"].iterrows():
        put(x["model"], "all", x["decade"], qwk=_r(x["qwk"]), lwk=_r(x["lwk"]))
    for _, x in wk["whole_overall"].iterrows():
        put(x["model"], "all", "all", qwk=_r(x["qwk"]), lwk=_r(x["lwk"]))
    # 昇降の κ (場所 t の階級別)
    m = movement_categories(t_res)
    m["decade"] = decade_of(m["n_basho_id"])
    for (model), g in m.groupby("model"):
        for div in DIVS + ["all"]:
            gd = g if div == "all" else g[g.division == div]
            for dec in sorted(set(g.decade)) + ["all"]:
                gg = gd if dec == "all" else gd[gd.decade == dec]
                put(model, div, dec, k_div=_r(kappa_unweighted(gg.div_act, gg.div_pred)) if len(gg) > 1 else None)
    return list(out.values())


def timeline_rows(res: pd.DataFrame) -> list[dict]:
    """対象場所ごとの指標 (主要な階級のみ)。"""
    r = res.copy()
    r["err"] = (r.pred_cat_level - r.act_cat).abs()
    r["exact"] = (r.err == 0).astype(float)
    r["w1"] = (r.err <= 1).astype(float)
    rows = []
    for div, label in (("Makuuchi", "Makuuchi"), ("Juryo", "Juryo"), ("Makushita", "Makushita"), (None, "all")):
        g = r if div is None else r[r.n_division == div]
        a = g.groupby(["n_basho_id", "model"]).agg(n=("err", "size"), exact=("exact", "mean"), w1=("w1", "mean"), mae=("err", "mean")).reset_index()
        for _, x in a.iterrows():
            rows.append({"basho": x["n_basho_id"], "division": label, "model": x["model"], "n": int(x["n"]),
                         "exact": _r(x["exact"], 3), "w1": _r(x["w1"], 3), "mae": _r(x["mae"], 2)})
    return rows


def explorer(res: pd.DataFrame, tr: pd.DataFrame, st: pd.DataFrame, db: Path, use_hositori: bool = True) -> dict:
    """幕内・十両の枠ごとの 実際 / LightGBM 予測 / 線形予測 を場所ごとにまとめる。

    use_hositori=False なら sumo-hositori 由来の漢字シコ名と部屋を入れず、ローマ字のシコ名だけにする
    (元データの再配布の可否が決まるまでの切り替え用。`export-dashboard --no-hositori`)。
    """
    if use_hositori:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        # 漢字シコ名 (幕内・十両の番付行。星取表 → 別場所 → マスタ の順に補完済み) と、幕内の部屋
        heya = pd.read_sql("SELECT s.basho_id, s.rikishi_id, h.heya_norm AS heya, s.shikona_jp AS kj FROM rikishi_basho_shikona s "
                           "LEFT JOIN rikishi_basho_heya h USING (basho_id, rikishi_id)", con)
        alln = pd.read_sql("SELECT basho_id, rikishi_id, shikona_en_at_basho AS en FROM banzuke", con)
        master_jp = {r: _jp_shikona_from_master(sj) for r, sj in con.execute("SELECT rikishi_id, shikona_jp FROM rikishi")}
        con.close()
        bidx = {b: i for i, b in enumerate(sorted(alln.basho_id.unique()))}
        kj_list: dict[int, list] = {}
        for r in heya.dropna(subset=["kj"]).itertuples():
            kj_list.setdefault(r.rikishi_id, []).append((bidx[r.basho_id], r.kj))
        # 幕下以下に落ちた力士など、その場所に漢字が無い者は、同じ力士でローマ字が同じ別場所の漢字を使う
        kj_by = {}
        j = heya.dropna(subset=["kj"]).merge(alln, on=["basho_id", "rikishi_id"])
        for r in j.itertuples():
            kj_by.setdefault((r.rikishi_id, str(r.en).rstrip("#").strip().lower()), r.kj)
        en_by = {(r.basho_id, r.rikishi_id): str(r.en).rstrip("#").strip().lower() for r in alln.itertuples()}
    else:
        heya = pd.DataFrame(columns=["basho_id", "rikishi_id", "heya", "kj"])
        kj_by, en_by, master_jp, kj_list, bidx = {}, {}, {}, {}, {}
    heya = heya.set_index(["basho_id", "rikishi_id"])
    st_i = st.set_index(["basho_id", "rikishi_id"])
    tr_i = tr.set_index(["n_basho_id", "rikishi_id"])
    rr = res[res.model.isin(["lgbm", "linear"])]
    out = []
    for tb, grp in rr.groupby("n_basho_id"):
        slots = st[(st.basho_id == tb) & st.division.isin(["Makuuchi", "Juryo"])].sort_values("banzuke_order")
        # 予想の位置と実際の位置の差 (それぞれの番付での半枚単位の通し位置。評価の指標と同じ定義)
        by_model = {m: g.assign(err=(g.pred_cat_level - g.act_cat).astype(int)).set_index("rikishi_id") for m, g in grp.groupby("model")}
        players: dict[int, int] = {}
        plist: list[list] = []

        def pid(rid):
            if rid in players:
                return players[rid]
            row_tb = st_i.loc[(tb, rid)] if (tb, rid) in st_i.index else None
            t = tr_i.loc[(tb, rid)] if (tb, rid) in tr_i.index else None
            name = row_tb["shikona_en_at_basho"] if row_tb is not None else (t["shikona_en_at_basho"] if t is not None else "?")
            hh = heya.loc[(tb, rid)] if (tb, rid) in heya.index else None
            kanji = hh["kj"] if hh is not None and isinstance(hh["kj"], str) else kj_by.get((rid, en_by.get((tb, rid))), "")
            kj_src = 0
            if not kanji and use_hositori:
                # 漢字が無い場合の補完 (順に): 同じ力士の最も近い場所の漢字 (ローマ字が違えば旗 1)、マスタの漢字 (旗 2)、カタカナ (旗 3: 近似)
                near = sorted(kj_list.get(rid, []), key=lambda x: abs(x[0] - bidx.get(tb, 0)))
                if near:
                    kanji, kj_src = near[0][1], 1
                elif master_jp.get(rid):
                    kanji, kj_src = master_jp[rid], 2
                else:
                    kanji, kj_src = romaji_to_katakana(name), 3
            er = {}
            for m in ("lgbm", "linear"):
                g = by_model.get(m)
                er[m] = int(g.err.loc[rid]) if g is not None and rid in g.index else 0
            tcode = _code(t["rank_name"], t["rank_number"], t["side"]) if t is not None else None
            acode = _code(row_tb["rank_name"], row_tb["rank_number"], row_tb["side"]) if row_tb is not None else None
            plist.append([name, kanji,
                          hh["heya"] if hh is not None and isinstance(hh["heya"], str) else "", tcode,
                          int(t["wins"]) if t is not None else None, int(t["losses"]) if t is not None else None,
                          int(t["absences"]) if t is not None else None, acode, er["lgbm"], er["linear"], kj_src])
            players[rid] = len(plist) - 1
            return players[rid]

        srows = [[_code(x["rank_name"], x["rank_number"], x["side"]), pid(int(x["rikishi_id"]))] for _, x in slots.iterrows()]
        qrows = {}
        for m in ("lgbm", "linear"):
            g = by_model.get(m)
            qrows[m] = [] if g is None else [[_code(x.pred_rank_name, x.pred_rank_number, x.pred_side), pid(int(rid))]
                                              for rid, x in g[g.pred_division.isin(["Makuuchi", "Juryo"])].sort_values("pred_slot_order").iterrows()]
        out.append({"b": tb, "p": plist, "s": srows, "q": qrows})
    return {"fields_player": ["name", "kanji", "heya", "t_rank", "t_w", "t_l", "t_a", "act_rank", "err_lgbm", "err_linear", "kanji_src"],
            "fields_slot": ["slot", "actual"], "fields_pred": ["slot", "player"], "basho": out}


def kanji_names(db: Path) -> dict[tuple[str, int], str]:
    """(場所, 力士) → 漢字シコ名 (幕内・十両の番付行。表 rikishi_basho_shikona)。"""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT basho_id, rikishi_id, shikona_jp FROM rikishi_basho_shikona WHERE shikona_jp IS NOT NULL").fetchall()
    con.close()
    return {(b, int(r)): k for b, r, k in rows}


def status_payload(tr: pd.DataFrame, st: pd.DataFrame, model_dir: Path, kanji: dict | None = None) -> dict:
    """横綱・大関ページ用。kanji があれば力士名を漢字にする (無い行はローマ字のまま)。"""
    hyp = json.loads((model_dir / "order_hypothesis.json").read_text())
    sev = json.loads((model_dir / "status_eval.json").read_text())
    names = st.set_index(["basho_id", "rikishi_id"])["shikona_en_at_basho"].to_dict()
    if kanji:
        names = {k: kanji.get(k, v) for k, v in names.items()}

    def nm(b, r):
        return names.get((b, int(r)), str(r))
    by_target = tr[tr.class_idx <= 1].set_index(["n_basho_id", "rikishi_id"])

    def detail(e):
        """外れた場所の力士ごとの内訳 (実際の順): 前場所の地位・成績と、次場所の実際の地位。地位は [枚数, 東西]。"""
        out = []
        for r in e["actual_order"]:
            x = by_target.loc[(e["target_basho"], r)]
            out.append({"name": nm(e["target_basho"], r), "from": [int(x["rank_number"]), x["side"]], "to": [int(x["n_rank_number"]), x["n_side"]],
                        "wins": int(x["wins"]), "losses": int(x["losses"]), "absences": int(x["absences"]), "draws": int(x["draws"])})
        return out
    exc = [{"rule": e["rule"], "group": e["group"], "basho": e["target_basho"],
            "pred": [nm(e["target_basho"], r) for r in e["predicted_order"]], "actual": [nm(e["target_basho"], r) for r in e["actual_order"]],
            "wins": {nm(e["target_basho"], r): w for r, w in e["wins_t"].items()},
            "detail": detail(e)} for e in hyp["exceptions"]]
    order = {k: hyp[k] for k in ("Yokozuna_A", "Yokozuna_B", "Yokozuna_C", "Ozeki_A", "Ozeki_B", "Ozeki_C")}
    # 角番ルールの混同行列 (年代別、真陰性も入れる)
    o = tr[tr.class_idx == 1].copy()
    o["actual"] = (o.n_rank_name != "Ozeki") & (o.n_rank_name != "Yokozuna")
    o["rule"] = rule_ozeki_demoted(o)
    o["decade"] = decade_of(o.basho_id)
    conf = []
    for dec, g in list(o.groupby("decade")) + [("all", o)]:
        conf.append({"decade": dec, "tp": int((g.actual & g.rule).sum()), "fp": int((~g.actual & g.rule).sum()),
                     "fn": int((g.actual & ~g.rule).sum()), "tn": int((~g.actual & ~g.rule).sum())})
    # 特例復帰 (陥落翌場所に関脇で10勝以上、1969年7月以降)
    sr = tr[(tr.basho_id >= "196907") & (tr.p1_class_idx == 1) & (tr.class_idx == 2)].copy()
    special = [{"basho": r.basho_id, "name": names.get((r.basho_id, r.rikishi_id), "?"), "wins": int(r.wins),
                "rule_fires": bool(r.wins >= 10), "returned": bool(r.n_rank_name == "Ozeki")} for r in sr.itertuples()]
    # 昇進: ルール vs 分類器 (status_eval)
    promo = {k: sev[k] for k in ("promotion_to_O", "promotion_to_Y")}
    return {"order_hypothesis": order, "order_exceptions": exc, "kadoban": conf, "special_return": special, "promotion": promo,
            "yokozuna_stays": {"n": sev["yokozuna_stays_yokozuna"]["n"], "rate": sev["yokozuna_stays_yokozuna"]["rate"]},
            "demotion_overall": sev["ozeki_demotion_rule"]["overall"]}


def export_dashboard(out: Path, model_dir: Path, db: Path, log=print, use_hositori: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_pickle(model_dir / "transitions.pkl")
    st = pd.read_pickle(model_dir / "states.pkl")
    metrics, timeline, expl = [], [], None
    for cfg, (tag, _label) in CONFIGS.items():
        z = np.load(model_dir / f"preds_{tag}.npz")
        preds = {k: z[k] for k in z.files if not k.startswith("_") and k in MODELS}
        if "_rikishi_id" in z.files:
            assert (z["_rikishi_id"] == tr["rikishi_id"].to_numpy()).all() and (z["_n_basho_id"] == tr["n_basho_id"].to_numpy().astype(str)).all()
        log(f"assess {tag}: {list(preds)}")
        res = assess(tr, st, preds, "b", "rules", None, START)
        metrics += metric_rows(res, cfg)
        if cfg == "all":
            timeline = timeline_rows(res)
            expl = explorer(res, tr, st, db, use_hositori)
            # 参考: 実際の次場所の枠の並び (次場所の番付を見ないと分からない情報) に入れた場合の指標 (全期間・全階級の行だけ)
            ref = assess(tr, st, preds, "b", "rules", None, START, structure="actual")
            ref_rows = [x for x in metric_rows(ref, "ref") if x["division"] == "all" and x["decade"] == "all"]
            del ref
            # 枠の数 (横綱〜小結の数、各段の人数) の予想の当たり方
            cnt_acc = slot_count_accuracy(slot_count_table(tr, st, "rules", None, START))
        del res
    pd.DataFrame(metrics)[["config", "model", "division", "decade", "n", "exact", "w1", "mae", "qwk", "lwk", "k_div"]] \
        .to_csv(out / "metrics.csv", index=False, float_format="%.4g")
    pd.DataFrame(timeline).to_csv(out / "timeline.csv", index=False)
    pd.DataFrame(ref_rows)[["model", "n", "exact", "w1", "mae", "qwk", "lwk", "k_div"]].to_csv(out / "ref_actual_structure.csv", index=False, float_format="%.4g")
    cnt_acc.to_csv(out / "slotcounts.csv", index=False, float_format="%.4g")
    sl = pd.DataFrame(json.loads((model_dir / "era_slopes.json").read_text()))[["window", "region", "n", "half_ranks_per_net_win", "se"]]
    sl.to_csv(out / "slopes.csv", index=False)
    imp = pd.DataFrame(json.loads((model_dir / "era_importance.json").read_text()))
    imp.to_csv(out / "importance.csv", index=False)
    (out / "status.json").write_text(json.dumps(status_payload(tr, st, model_dir, kanji_names(db) if use_hositori else None), ensure_ascii=False, separators=(",", ":")))
    (out / "explorer.json").write_text(json.dumps(expl, ensure_ascii=False, separators=(",", ":")))
    counts = json.loads((model_dir / "dataset_counts.json").read_text())
    meta = {"generated_from": "backend/data/model (評価結果)", "transitions": int(len(tr)),
            "evaluated_rows": int((tr.n_basho_id >= START).sum()),
            "scored_rows": int(next(x["n"] for x in metrics if x["division"] == "all" and x["decade"] == "all")), "target_basho": int(tr[tr.n_basho_id >= START].n_basho_id.nunique()),
            "first_target": START, "last_target": str(tr.n_basho_id.max()), "counts": counts,
            "models": MODELS, "divisions": DIVS, "configs": {k: v[1] for k, v in CONFIGS.items()}}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    tot = sum(f.stat().st_size for f in out.glob("*"))
    log(f"exported to {out}: {tot / 1e6:.2f} MB total")
    for f in sorted(out.glob("*")):
        log(f"  {f.name}: {f.stat().st_size / 1e3:.0f} KB")
