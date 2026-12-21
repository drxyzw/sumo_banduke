# frontend: 番付予想ダッシュボード (Quarto + Observable JS)

`_quarto.yml` の website。グラフは Observable Plot を JavaScript (ojs セル) で描くので、**レンダリングに Python/R は不要**で Quarto だけで動く。
データは `data/` の CSV/JSON (リポジトリにコミットする) を `FileAttachment` で読む。

## 再生成の手順

```sh
# 1. 評価結果からダッシュボード用データを書き出す (backend/ で。.venv が必要で、評価の出力 backend/data/model/ が前提)
cd backend
.venv/bin/python -m banzuke_model export-dashboard --out ../frontend/data

# 2. サイトをレンダリング (Quarto が必要。出力は frontend/_site)
cd ..
quarto render frontend
python3 -m http.server -d frontend/_site 8000     # http://127.0.0.1:8000 で確認
```

- `export-dashboard` は `data/model/preds_main_b.npz` と `preds_roll10_b.npz` (`evaluate` が保存する予測) から、地位ルール rules の割り当て結果を作り直して集計する (再学習はしない)。
  前提の評価の流れは `backend/model_results.md` を参照。
- 出力: `metrics.csv` (段×年代×モデルの指標)、`timeline.csv` (場所ごとの指標)、`slopes.csv` / `importance.csv` (時代別の要因)、
  `status.json` (横綱・大関)、`explorer.json` (番付エクスプローラー)、`meta.json`。全部で数MB。
- 公開: `.github/workflows/publish.yml` が、`main` への push で `frontend/**` が変わったときに `quarto render frontend` して GitHub Pages に公開する
  (リポジトリの Settings > Pages > Source を "GitHub Actions" にする)。

## 構成
- `index.qmd` 番付エクスプローラー (トップページ) / `overview.qmd` 概要と精度の推移 / `factors.qmd` 時代別の要因 / `yokozuna-ozeki.qmd` 横綱・大関 / `method.qmd` 手法と限界
- `lib/common.js` モデル名・色・段名・位置コードの日本語表示 (全ページ共通。モデルの色は全ページで同じ)
- `styles.css` 共通スタイル (ライト/ダーク両対応)
