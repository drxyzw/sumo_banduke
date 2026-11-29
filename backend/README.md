# backend: データ層 (sumo-api.com -> ローカルキャッシュ -> SQLite)

標準ライブラリのみ (Python 3.10+)。`backend/` で実行する。

## コマンド

```
python -m sumo_data fetch [--first YYYYMM] [--last YYYYMM] [--workers 4] [--force]
python -m sumo_data build
python -m sumo_data update        # fetch + build
python -m unittest discover -s tests -t .
```

- `fetch`: `data/raw/` に gzip JSON でキャッシュ。初回は 195803〜現在の全場所 (約410場所 x 7 リクエスト) を取得。
  `data/raw/state.json` の `final` に載っている場所は二度と API に問い合わせない。
  確定条件: 千秋楽 + 2日 < 今日、または「データなしの場所 (中止など) で開催月が過ぎている」。
  未確定の場所 (開催中・直近) と力士マスタ (`/rikishis`、数リクエスト) だけ毎回取り直す。
  場所単位で完了ごとに state を保存するので、中断しても再実行で続きから (失うのは実行中の最大 workers 場所分)。
- `build`: `data/raw` から `data/sumo.db` を毎回作り直す (ネットワーク不使用)。

### 取得が遅かった原因と対策
サーバーは帯域が細く、`Accept-Encoding` なしだと Jonidan 1リクエスト (約560KB) に80秒以上かかった。
gzip を要求すると約18KBになり数秒で返る。それでもサーバー側の応答に1リクエスト約4〜6秒かかるため、
場所単位で並列 (既定4、全取得は6で実行) + 共有レートリミッタ (0.2秒間隔) にしている。

## テーブル (data/sumo.db)

- `basho(basho_id, start_date, end_date, location, has_data)` — `has_data=0` は中止/データなし。
- `rikishi(rikishi_id, shikona_en, shikona_jp, heya, birth_date, shusshin, height, weight, debut, intai, sumodb_id, nsk_id, in_master)`
  — `heya` は**現在**の部屋。`in_master=0` は /rikishis マスタに無く番付データから補った行 (シコ名のみ)。
- `banzuke(basho_id, rikishi_id, division, rank_raw, rank_value, rank_name, rank_number, side, banzuke_order, shikona_en_at_basho, wins, losses, absences)`
  PK (basho_id, rikishi_id)。`banzuke_order` は場所内の通し順 (rank_value 昇順、東→西、API の並び順)。
- `bout(basho_id, day, rikishi_id, opponent_id, result, kimarite, division)` PK (basho_id, day, rikishi_id)
  — 1取組につき両力士の視点で2行。取組なしの日 ("") は行を作らない。
  休場 (`result='absent'`) は行を作り、`opponent_id`/`kimarite` は NULL。`division` は rikishi_id 側の所属階級
  (十両との対戦など階級をまたぐ取組も含まれる)。

## 既知の制限
- 部屋 (heya) の履歴は API に無い (`/rikishi/{id}`, `/ranks`, `/shikonas`, `/measurements` を確認: 部屋は現在値のみ)。
  部屋の移籍・閉鎖は過去の場所には反映されない。
- 不戦勝/不戦敗は API では `result="fusen win"/"fusen loss"`。`bout.result` は win/loss に正規化し `fusen=1` を立てる
  (API の wins/losses にも含まれる)。
- 古い年代は取組データが欠ける: 1950〜80年代の下位4階級は多くの力士で `record` が空
  (`banzuke` には wins/losses があるが `bout` 行なし。約8.5万 banzuke 行)。
  `kimarite` は 1960〜1990年代前半に NULL が多い (2000年以降は勝敗取組すべて有り)。
- `absent` 行は `record` のスロット単位。下位階級は7番相撲なので、休場後の「取組予定のない日」も absent になり、
  `banzuke.absences` (API 集計値) と一致しないことがある。休場日数が必要なら `banzuke.absences` を使うこと。
- 前相撲などで番付 (banzuke) に載らない力士が対戦相手として現れる (特に近年)。マスタに無い7名は `rikishi.in_master=0`。
  相手側の行が無いため鏡行が欠ける取組がある (202503 に集中)。
- `day=16` は優勝決定戦など (1950〜80年代に散発)。
- シコ名 (`shikona_en_at_basho`) には末尾 `#` が付くことがある (約7700行)。
- 'Makushita 60 TD' (付出) は `rank_name='Makushita'`, `tsukedashi=1`。幕下で東西の無い表記が6行ある (side NULL)。
- 201103 (八百長問題) と 202005 (コロナ) は開催なしで `has_data=0`。
- 部屋 (heya) は現在値。引退力士も最終所属ではなく API が返す値。
