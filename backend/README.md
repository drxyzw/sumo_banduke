# backend: データ層 (sumo-api.com -> ローカルキャッシュ -> SQLite)

標準ライブラリのみ (Python 3.10+)。`backend/` で実行する。

## コマンド

```
python -m sumo_data [--data-dir DIR] fetch [--first YYYYMM] [--last YYYYMM] [--workers 4] [--force]
python -m sumo_data [--data-dir DIR] build
python -m sumo_data [--data-dir DIR] update        # fetch + build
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
- `banzuke(basho_id, rikishi_id, division, rank_raw, rank_value, rank_name, rank_number, tsukedashi, side, banzuke_order, shikona_en_at_basho, wins, losses, absences)`
  PK (basho_id, rikishi_id)。`banzuke_order` は場所内の通し順 (階級 Makuuchi→Jonokuchi、rank_value 昇順、東→西、API の並び順の順。
  rank_value は階級間で重なる (Makushita 101 = Sandanme 1 など) ので階級を先に並べる)。
- `bout(basho_id, day, rikishi_id, opponent_id, result, is_playoff, fusen, kimarite, division)` PK (basho_id, day, rikishi_id)
  — 1取組につき両力士の視点で2行。取組なしの日 ("") は行を作らない。
  休場 (`result='absent'`) は行を作り、`opponent_id`/`kimarite` は常に NULL (202503 以降 API は休場スロットに
  実在しない相手ID 7402 を入れてくるので、ソースの値に関わらず NULL にしている)。`is_playoff=1` は day>15 (下記)。
  `fusen=1` は不戦勝/不戦敗。`division` は rikishi_id 側の所属階級
  (十両との対戦など階級をまたぐ取組も含まれる)。

## 既知の制限
- 部屋 (heya) の履歴は API に無い (`/rikishi/{id}`, `/ranks`, `/shikonas`, `/measurements` を確認: 部屋は現在値のみ)。
  部屋の移籍・閉鎖は過去の場所には反映されない。
- `--data-dir` はサブコマンドの**前**に置く (`python -m sumo_data --data-dir X fetch`)。既定は `backend/data`。
- `fetch` の既定の最終場所は「今日より後の次の場所」(番付は開催約2週間前に公開されるため)。
  未公開の間は空応答で、確定扱いにしない (確定は endDate+2日 過ぎ、または既知の中止 201103/202005 のみ)。
  毎回その場所を1リクエストだけ試し、公開されたら取り込む。開催中は確定せず毎回取り直す。
- 1場所の6階級ファイルは一時ディレクトリに全部書いてから置き換える (部分的な場所は残らない)。
  `build` は、番付ファイルが6階級そろっていない場所や、確定済みなのにキャッシュが無い場所があれば例外で止まる。
- 不戦勝/不戦敗は API では `result="fusen win"/"fusen loss"`。`bout.result` は win/loss に正規化し `fusen=1` を立てる
  (API の wins/losses にも含まれる)。
- **休場行**: `absent` 行の相手・決まり手は常に NULL。休場だけの短い record (例 `['absent','absent']`) は
  日 1..n のスロットとして入る (実際の休場日とは限らない)。
- **absences の信頼性**: `absent` 行はスロット単位。下位階級は7番相撲なので、取組予定のない日も absent に
  なりうる。`banzuke.absences` (API 集計) も一部の関取で信頼できない。休場日数が必要なら両方を疑うこと。
- **ID の取り違え (202503)**: 202503 の他人の record には、番付にも /rikishi/{id} (204) にも存在しない
  対戦相手ID (幽霊ID: 9036,9037,9038,9042,9043,9044,9046) が現れる。それぞれ同じ場所の実在力士
  (335,8903,466,475,8938,493,8940) と同一人物。さらに、実在の別人が他の力士のID・名前で現れる例もある
  (例: 実在の Souga 466 は他人の record では幽霊 9038 'Souga'、別人の 598 'Soga' が ID 466 / 名前 'Soga' で現れる。
  466 本人の record は正しい)。build は2パスで補正する。
  - パス1 (幽霊ID): 場所内の番付に載っていない相手IDを、(1) その日その力士と当たったと相手側が記録している
    番付内の力士が一意ならそれ、(2) なければ同シコ名 (末尾 `#` 除く) が一意ならそれ、に付け替える。
  - パス2 (番付内の別人ID): スロットのシコ名が、そのIDの番付上のシコ名と**異なる**場合だけ対象。補正後の記録で
    鏡を引いて一意に別の力士 (または同シコ名の一意な力士) を指し、元の相手の記録が自分を指していなければ付け替える。
    名前が一致するスロットは触らない。
  現データでは 202503 で幽霊ID 49 取組 + 番付内 7 取組 (466→598) = 56 取組を補正 (ビルド時にログ表示)。
  補正できなかった ID はそのまま残し rikishi に `in_master=0` で入れる (現データでは 0 件)。
  補正後、day<=15 で鏡行が欠ける/矛盾する取組は 7 件: 197411 の 5 件 (相手が番付に載っていない) と、
  202603 day6 (529 vs 8913) の双方不戦敗 2 件 (両方 loss)。202503 は 0 件。
- **優勝決定戦 (`is_playoff`)**: day>15 の record は優勝決定戦 (1990年前の下位階級にのみ入っていて欠落が多い)。
  `bout.is_playoff=1` とし、勝敗集計 (W-L) には含めないこと。現代の決定戦は番付の record に入っていない
  (torikumi は取得していない) ので、決定戦のカバレッジは部分的。day=16 の行は鏡行の突き合わせも不揃い。
- **banzuke の W-L と bout の W-L**: 1990年前は record が欠ける・疎 (約8.5万 banzuke 行は bout 行なし、
  それ以外にも欠落あり)。1990年以降は、bout (playoff除く) から数えた勝敗が banzuke.wins/losses と一致しないのは
  16行だけで、API 側の集計誤りと見られる (例: 202507 十両 錦木 id16 の集計 7-7 に対し実際は 8-7)。
  `kimarite` は 1960〜1990年代前半に NULL が多い (2000年以降の勝敗取組はすべて有り)。
- **番付の同位置重複**: 同じ階級・枚数・東西に複数人 (階級・名称・枚数・東西が同じ位置: 付出 (TD) の衝突を含めて 157 位置 / 118 場所、付出を除くと 138 位置 / 103 場所) が載ることがある。
  `banzuke_order` は API のリスト順で決めている。196511 には 'Jonokuchi 0' という枚数0の表記がある。
- **付出**: 'Makushita 60 TD' などは `rank_name='Makushita'`, `tsukedashi=1`。東西が無い幕下表記6行
  (196005/2671, 196103/2573, 196505/2610, 196601/2310, 196603/2660, 197001/1032) は付出と解釈し
  `tsukedashi=1`、side は載っているリスト (east/west) から決める。
- マスタの '-' (heya, shusshin など) は NULL にしている。
- シコ名 (`shikona_en_at_basho`) には末尾 `#` が付くことがある (約7700行)。
- 201103 (八百長問題) と 202005 (コロナ) は開催なしで `has_data=0`。次の場所 (例 202701) も番付が公開されるまで
  `has_data=0` になるが、中止ではなく未公開 (確定扱いにならず毎回再取得される)。
- `build` は、開催日付があるのに6階級の番付がすべて空の場所があれば例外で止まる。
- 部屋 (heya) は現在値。引退力士も最終所属ではなく API が返す値。
