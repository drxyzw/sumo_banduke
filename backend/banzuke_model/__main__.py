"""使い方 (backend/ で、.venv を使って実行):

    python -m banzuke_model dataset                 # 遷移データセットを data/model/ に保存し件数を表示
    python -m banzuke_model hypothesis              # 横綱・大関の序列仮説の検定
    python -m banzuke_model status                  # 昇進・陥落ルールと分類器の評価
    python -m banzuke_model evaluate --scale c --window 0 --models stay,net_half,net_fit,linear,lgbm,rf --tag main
    python -m banzuke_model kappa --scale b --models all --status none,rules --tag main   # 保存済みの予測から QWK・κ を計算 (status は none/rules のみ。clf は未対応)
    python -m banzuke_model export-dashboard --out ../frontend/data   # ダッシュボード用データ (コミットする)。--no-hositori で漢字シコ名・部屋を除く
    # 重い処理 (evaluate) は 10コア/14GB 機で全部並列にするとメモリ・CPU 不足で落ちる。同時に動かすのは最大2プロセス、合計スレッド数は約5まで
    #   (例: --n-jobs 2 か 3 で2本)。空きメモリ (free) が約4GB未満なら新しく起動しない。
    #   --n-jobs N (または環境変数 BANZUKE_N_JOBS) で LightGBM/RF のスレッド数を変える (既定: モデル 3、昇進分類器 4)
    python -m banzuke_model eras                    # 時代ごとの係数・特徴量重要度
    python -m banzuke_model report                  # 結果を data/model/results.json にまとめる
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
OUT = BACKEND / "data" / "model"


def _load():
    return pd.read_pickle(OUT / "transitions.pkl"), pd.read_pickle(OUT / "states.pkl")


def _dump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(prog="banzuke_model")
    p.add_argument("cmd", choices=["dataset", "hypothesis", "status", "evaluate", "kappa", "eras", "report", "export-dashboard"])
    p.add_argument("--scale", default="c", choices=["a", "b", "c"], help="予測する尺度 (a=モデル区分内, b=番付全体, c=固定ラベル)")
    p.add_argument("--window", type=int, default=0, help="学習に使う直近年数 (0=拡張窓=全過去)")
    p.add_argument("--models", default="stay,net_half,net_fit,region_slope,linear,lgbm,rf")
    p.add_argument("--status", default="none,rules,clf", help="地位ルールの使い方 (none/rules/clf をカンマ区切り)")
    p.add_argument("--start", default="196501")
    p.add_argument("--tag", default="main")
    p.add_argument("--n-jobs", type=int, default=None, help="LightGBM/RF のスレッド数 (既定: モデル 3、昇進分類器 4)")
    p.add_argument("--preds-tag", default=None, help="evaluate --from-preds: preds を読むタグ (省略時は --tag)")
    p.add_argument("--jk0-unknown", action="store_true", help="感度分析: 序ノ口で取組0番の引退者を「引退の知らせなし」として扱う (番付外転落の予想規則で予想する)")
    p.add_argument("--from-preds", action="store_true", help="evaluate: 学習をやり直さず、保存済みの preds_{tag}.npz から評価の集計だけやり直す (枠の予想の変更後など)")
    p.add_argument("--no-hositori", action="store_true", help="export-dashboard: 漢字シコ名と部屋 (sumo-hositori 由来) を入れない")
    p.add_argument("--out", default=str(BACKEND.parent / "frontend" / "data"), help="export-dashboard の出力先")
    a = p.parse_args()
    if a.n_jobs:
        import os
        os.environ["BANZUKE_N_JOBS"] = str(a.n_jobs)   # models / status を import する前に設定する
    OUT.mkdir(parents=True, exist_ok=True)

    if a.cmd == "dataset":
        from .dataset import build_transitions
        tr, st, counts = build_transitions(BACKEND / "data" / "sumo.db", BACKEND / "data" / "raw")
        tr.to_pickle(OUT / "transitions.pkl")
        st.to_pickle(OUT / "states.pkl")
        _dump(counts, "dataset_counts.json")
        print(json.dumps(counts, ensure_ascii=False, indent=1))
        return
    tr, st = _load()
    if a.cmd == "hypothesis":
        from .analysis import order_hypothesis
        r = order_hypothesis(tr)
        _dump(r, "order_hypothesis.json")
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("exceptions")}, ensure_ascii=False, indent=1)[:3000])
    elif a.cmd == "status":
        from .analysis import status_eval
        r = status_eval(tr, a.start)
        _dump(r, "status_eval.json")
        from .analysis import ozeki_ordered_logit
        _dump(ozeki_ordered_logit(tr), "ozeki_ordered_logit.json")
        print("saved status_eval.json, ozeki_ordered_logit.json")
    elif a.cmd == "evaluate":
        from .evaluate import assess, promo_predictions, run_predictions, spearman_by, summarize
        names = a.models.split(",")
        import numpy as np
        if a.from_preds:
            z = np.load(OUT / f"preds_{a.preds_tag or a.tag}.npz")
            assert int(z["_n_rows"]) == len(tr) and (z["_rikishi_id"] == tr["rikishi_id"].to_numpy()).all(), "preds が transitions.pkl と一致しない"
            preds = {k: z[k] for k in z.files if not k.startswith("_")}
        else:
            preds = run_predictions(tr, a.scale, names, a.start, a.window or None)
        tr2, probs = promo_predictions(tr, a.start)
        if a.jk0_unknown:
            m0 = (st.division == "Jonokuchi") & (st.played == 0) & (st.retire_known == 1)
            print("jk0-unknown: 序ノ口0番の引退者", int(m0.sum()), "人を引退の知らせなしに変更", flush=True)
            st = st.copy(); st.loc[m0, "retire_known"] = 0
        # κ などを再学習なしで計算するために予測 d を保存。行の対応を確かめられるようにキー (rikishi_id, 対象場所) と行数も入れる
        if not a.from_preds:
            np.savez_compressed(OUT / f"preds_{a.tag}.npz", **preds, _rikishi_id=tr["rikishi_id"].to_numpy(),
                                _n_basho_id=tr["n_basho_id"].to_numpy().astype(str), _n_rows=np.array(len(tr)))
        res = []
        for mode in a.status.split(","):
            res.append(assess(tr2, st, preds, a.scale, mode, probs, a.start))
        res = pd.concat(res, ignore_index=True)
        res.to_pickle(OUT / f"assess_{a.tag}.pkl")
        # 枠の数の予想の当たり方 (モデルによらないので status ごとに1回)。参考: 実際の次場所の枠に入れる評価 (次場所の番付を見ないと分からない情報を使うので甘い)
        from .evaluate import dropoff_accuracy, slot_count_accuracy, slot_count_table
        cnt = pd.concat([slot_count_table(tr2, st, mode, probs, a.start) for mode in a.status.split(",")], ignore_index=True)
        cnt.to_csv(OUT / f"slotcounts_{a.tag}.csv", index=False)
        dropoff_accuracy(cnt[cnt.status == cnt.status.iloc[0]]).to_csv(OUT / f"dropoff_accuracy_{a.tag}.csv", index=False)
        slot_count_accuracy(cnt).to_csv(OUT / f"slotcount_accuracy_{a.tag}.csv", index=False)
        # d の MAE (予測そのものの精度。a 尺度は同じ区分に留まる行のみ)
        y = {s: tr[f"d_{s}"].to_numpy() for s in ("a", "b", "c")}
        mae = []
        ev = (tr.n_basho_id >= a.start).to_numpy()
        for m, pv in preds.items():
            ok = ev & ~pd.isna(pv) & ~pd.isna(y[a.scale])
            same = ok & (tr.model_div == tr.n_model_div).to_numpy()
            mae.append({"model": m, "scale": a.scale, "mae_units_all": float(abs(pv[ok] - y[a.scale][ok]).mean()),
                        "mae_units_same_group": float(abs(pv[same] - y[a.scale][same]).mean())})
        _dump(mae, f"dmae_{a.tag}.json")
        for key, by in (("overall", ["model", "status"]), ("division", ["model", "status", "division"]),
                        ("decade", ["model", "status", "decade"]), ("decade_division", ["model", "status", "decade", "division"]),
                        ("mdiv", ["model", "status", "mdiv"])):
            summarize(res, by).to_csv(OUT / f"summary_{a.tag}_{key}.csv", index=False)
        spearman_by(res, ["model", "status", "division"]).to_csv(OUT / f"spearman_{a.tag}_division.csv", index=False)
        spearman_by(res, ["model", "status", "decade", "division"]).to_csv(OUT / f"spearman_{a.tag}_decade_division.csv", index=False)
        print(summarize(res, ["model", "status"]).round(3).to_string(), flush=True)
        # 参考: 実際の次場所の枠の並びに入れる評価 (次場所の番付を見ないと分からない情報を使うので甘い)。メモリを抑えるため、集計のあとで rules だけ
        del res
        ref = assess(tr2, st, preds, a.scale, "rules", probs, a.start, structure="actual")
        summarize(ref, ["model", "status"]).to_csv(OUT / f"summary_{a.tag}_ref_actual_overall.csv", index=False)
        summarize(ref, ["model", "status", "division"]).to_csv(OUT / f"summary_{a.tag}_ref_actual_division.csv", index=False)
        summarize(ref, ["model", "status", "mdiv"]).to_csv(OUT / f"summary_{a.tag}_ref_actual_mdiv.csv", index=False)
        del ref
    elif a.cmd == "kappa":
        import numpy as np
        from .evaluate import assess
        from .metrics import movement_kappa_tables, weighted_kappa_tables
        if "clf" in a.status.split(","):
            raise SystemExit("kappa: --status clf は未対応です (none と rules のみ)。分類器の確率を保存していないため。")
        z = np.load(OUT / f"preds_{a.tag}.npz")
        preds = {k: z[k] for k in z.files if not k.startswith("_")}
        if "_rikishi_id" in z.files:       # 行の位置で対応づけるので、保存時のキーが現在の遷移データと一致することを確かめる
            assert int(z["_n_rows"]) == len(tr), "preds の行数が transitions.pkl と違う"
            assert (z["_rikishi_id"] == tr["rikishi_id"].to_numpy()).all() and (z["_n_basho_id"] == tr["n_basho_id"].to_numpy().astype(str)).all(), \
                "preds の rikishi_id / 対象場所が transitions.pkl と一致しない (データセットを作り直した後は evaluate をやり直す)"
        else:
            import warnings
            warnings.warn("preds にキーが無い古い形式。行数だけ確認して、現在の transitions.pkl と対応していると仮定します")
            assert all(len(v) == len(tr) for v in preds.values()), "preds の行数が transitions.pkl と違う"
        names = [m for m in a.models.split(",") if m in preds] if a.models != "all" else list(preds)
        wk, mk = {}, {}
        for mode in [m for m in a.status.split(",") if m in ("none", "rules")]:
            res = assess(tr, st, {m: preds[m] for m in names}, a.scale, mode, None, a.start)
            for k, v in weighted_kappa_tables(res).items():
                wk.setdefault(k, []).append(v)
            for k, v in movement_kappa_tables(res).items():
                mk.setdefault(k, []).append(v)
            del res
        for k, v in {**wk, **mk}.items():
            pd.concat(v, ignore_index=True).to_csv(OUT / f"kappa_{a.tag}_{k}.csv", index=False)
        print("saved kappa_%s_*.csv" % a.tag)
    elif a.cmd == "export-dashboard":
        from .export import export_dashboard
        export_dashboard(Path(a.out).resolve(), OUT, BACKEND / "data" / "sumo.db", use_hositori=not a.no_hositori)
    elif a.cmd == "eras":
        from .eras import importance_table, slope_table
        _dump(slope_table(tr), "era_slopes.json")
        _dump(importance_table(tr), "era_importance.json")
        print("saved era_slopes.json, era_importance.json")
    elif a.cmd == "report":
        res = {"files": sorted(f.name for f in OUT.glob("*") if f.suffix in (".json", ".csv"))}
        # 指標の表 (評価の要約・κ) をまとめて入れる: キー = ファイル名 (拡張子なし)、値 = 行のリスト
        tabs = {}
        for f in sorted(OUT.glob("*.csv")):
            if f.name.startswith(("summary_", "spearman_", "kappa_")):
                tabs[f.stem] = pd.read_csv(f).round(5).to_dict("records")
        res["tables"] = tabs
        for f in ("dataset_counts", "order_hypothesis", "status_eval", "ozeki_ordered_logit", "era_slopes", "era_importance"):
            pth = OUT / f"{f}.json"
            if pth.exists():
                res[f] = json.loads(pth.read_text())
        _dump(res, "results.json")
        print("saved results.json")


if __name__ == "__main__":
    main()
