"""使い方 (backend/ で、.venv を使って実行):

    python -m banzuke_model dataset                 # 遷移データセットを data/model/ に保存し件数を表示
    python -m banzuke_model hypothesis              # 横綱・大関の序列仮説の検定
    python -m banzuke_model status                  # 昇進・陥落ルールと分類器の評価
    python -m banzuke_model evaluate --scale c --window 0 --models stay,net_half,net_fit,linear,lgbm,rf --tag main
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
    p.add_argument("cmd", choices=["dataset", "hypothesis", "status", "evaluate", "eras", "report"])
    p.add_argument("--scale", default="c", choices=["a", "b", "c"], help="予測する尺度 (a=モデル区分内, b=番付全体, c=固定ラベル)")
    p.add_argument("--window", type=int, default=0, help="学習に使う直近年数 (0=拡張窓=全過去)")
    p.add_argument("--models", default="stay,net_half,net_fit,linear,lgbm,rf")
    p.add_argument("--status", default="none,rules,clf", help="地位ルールの使い方 (none/rules/clf をカンマ区切り)")
    p.add_argument("--start", default="196501")
    p.add_argument("--tag", default="main")
    a = p.parse_args()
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
        preds = run_predictions(tr, a.scale, names, a.start, a.window or None)
        tr2, probs = promo_predictions(tr, a.start)
        res = []
        for mode in a.status.split(","):
            res.append(assess(tr2, st, preds, a.scale, mode, probs, a.start))
        res = pd.concat(res, ignore_index=True)
        res.to_pickle(OUT / f"assess_{a.tag}.pkl")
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
        print(summarize(res, ["model", "status"]).round(3).to_string())
    elif a.cmd == "eras":
        from .eras import importance_table, slope_table
        _dump(slope_table(tr), "era_slopes.json")
        _dump(importance_table(tr), "era_importance.json")
        print("saved era_slopes.json, era_importance.json")
    elif a.cmd == "report":
        res = {"files": sorted(f.name for f in OUT.glob("*") if f.suffix in (".json", ".csv"))}
        for f in ("dataset_counts", "order_hypothesis", "status_eval", "ozeki_ordered_logit", "era_slopes", "era_importance"):
            pth = OUT / f"{f}.json"
            if pth.exists():
                res[f] = json.loads(pth.read_text())
        _dump(res, "results.json")
        print("saved results.json")


if __name__ == "__main__":
    main()
