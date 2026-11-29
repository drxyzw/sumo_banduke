# backend: データ層 (sumo-api.com -> ローカルキャッシュ -> SQLite)

標準ライブラリのみ (Python 3.10+)。`backend/` で実行する。

## コマンド

```
python -m prepare_data [--data-dir DIR] fetch [--first YYYYMM] [--last YYYYMM] [--workers 4] [--force]
python -m prepare_data [--data-dir DIR] build
python -m prepare_data [--data-dir DIR] update        # fetch + build
python -m prepare_data [--data-dir DIR] fetch-hositori [--interval 3]   # 部屋情報の元データ (星取表) をキャッシュ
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
- `--data-dir` はサブコマンドの**前**に置く (`python -m prepare_data --data-dir X fetch`)。既定は `backend/data`。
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
  (torikumi は決定戦のためには取得していない。補正の証拠集めの限られた場所/日だけ `data/raw/torikumi/` に取得) ので、決定戦のカバレッジは部分的。day=16 の行は鏡行の突き合わせも不揃い。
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

## 補正・休場日数・部屋 (API 以外のデータ)

### 補正 `corrections.csv`
- `backend/corrections.csv` (basho_id, rikishi_id, field, api_value, corrected_value, source, note) を build が API 値の上に適用する
  (raw は変更しない)。`api_value` が現在の API 値と違えば build は例外で止まる。
- 適用結果は `corrections` テーブルに記録。`banzuke.wins_api / losses_api / absences_api` は常に API の元の値。
  `field` は `wins|losses|absences` (banzuke) と `bout.day<N>.result` (bout)。
- 現在 11 行 (各行の note に証拠を書いている):
  - 202507 十両 2 行 (wins/losses): 星取表で確認。
  - 199503 の 5667 (bout 1 行, 2日目): 序ノ口 沖ノ石(5667)-矢風(5949) は沖ノ石の病気休場と矢風の廃業による両者不戦敗
    (日刊スポーツ 2022-07-21 の過去事例)。record の不戦勝が誤りで API 集計 0-3-4 が正しいので bout を負に直した (`[double-loss]`)。
  - 199301 の 6147 (bout 1 行, 6日目の不戦): record は 6147 の不戦勝だが、torikumi は勝者なし (winnerId=0)、
    API 集計は 6147 (0-3-4)・相手 6080 (2-4-1) とも負に数える → 双方不戦敗 (`[double-loss]`)。bout を集計に合わせた。
  - 199411 の 5964/6022 (3日目)、199511 の 3651/5366 (7日目)、202207 の 242/254 (12日目) は bout 側を直した。
    当初は API 集計の誤りと見たが、**次場所の番付位置** (同じ成績の力士群との整合) で API 集計の方が正しいと
    分かったため (例: 5964 は 4-3 の群 J81-93 に整合、3-4 なら J125-135)、record/torikumi と食い違う bout を集計に合わせた。
    202207 の 12 日目は両者不戦敗 (`[double-loss]`): 小原(浅香山)-琴ノ藤(佐渡ケ嶽)、琴大樹(佐渡ケ嶽)-魁郷(浅香山)
    (日刊スポーツ 2022-07-21)。協会公式プロフィール (小原 令和四年七月場所 西三段目十九枚目) も「3勝3敗1休」で
    12日目不戦敗・13〜15日目やすみ。集計の「休1」は、部屋の休場後に取らなかった7番目の取組 (record に対応スロットは無い)。
- **bout 補正の検査**: build は、bout 補正のたびに相手の同日の結果が反対 (win/loss) であること
  (双方 loss は note に `[double-loss]` が必要)、本人と相手の `banzuke.wins/losses` が bout の勝敗数と一致する
  ことを確かめ、矛盾すれば例外で止まる。
- 当初「W-L の API 集計が間違い」と見えた 16 行のうち **6 行は引き分け** (kimarite `itamiwake`) で、
  API 集計が正しく bout 側の扱いが誤りだった。`itamiwake`/`hikiwake` の取組は `bout.result='draw'` にしている
  (26 行 = 13 取組、`banzuke.draws` に力士ごとの数)。引き分けは勝敗・休場に数えない。
- sumo.or.jp の力士大系は汎用 UA ではリダイレクトで弾かれ取得できなかった (回避はしていない)。202207 の根拠は日刊スポーツの記事と
  協会プロフィールの記載 による。
- 補正後、1990年以降の bout 勝敗 (引分・決定戦除く) と banzuke 勝敗の不一致は 0 行 (最終ビルドで確認)。1990年前の関取の不一致 204 行は、
  record に取組の無い日がある場所 (196503 の 7日目、196505 の 6日目、197811 の 5日目。幕内の全員がその日だけ欠落)
  に集中しており、API の record のデータ欠落。

### 関取の休場日数
- 幕内・十両は全期間 15 日制 (全 411 場所が15日間、関取の非決定戦の取組は day<=15 のみ)。
- `banzuke.absences` は幕内・十両について 15 - 勝 - 負 - 引分 に再計算 (API 値は `absences_api`)。
  ただし **引退した場所は API 値のまま**: その力士の最後の番付登場で、かつマスタの引退日が場所終了日以前 (**マスタの intai は月精度 `YYYY-MM-01` で、`retired_in_basho` は「その月かそれ以前に引退」の意味。日付での前後は判定できない**)、
  かつ 勝+負+引分+休 < 15 の行は `retired_in_basho=1`、足りない日数は `retired_days` (休場には含めない)。
  例: 201105 の 15 行 (八百長問題で引退) は 0-0-0 で retired_days=15。
- 結果: 幕内・十両 27,908 行のうち retired_in_basho=1 は 125 行、absences を変えた行は 27 行
  (1950年代 1, 60年代 15, 70年代 4, 80年代 7。すべて 0勝0敗0休 の行で、全休と判断)。
  勝+負+引分 > 15 の行はない。
- 202409 Takakeisho (id 1): API 0-3-10 だが bout には 12 日の absent スロット (4〜15日目)。
  マスタの引退日が 2024-09-01 で、かつこの場所が最後の登場のため `retired_in_basho=1, retired_days=2`
  (absences は API の 10 のまま)。マスタの引退日が実際と食い違う可能性があり、休場扱いなら 12 日。
- 下位階級の `absences` は API 値のまま (absent スロットは取組予定のない日も含み、信頼できない)。

### 部屋の履歴 (sumo-hositori.com)
- 出典: sumo-hositori.com (大相撲星取表、個人サイト)。汎用 UA、1ページずつ 3 秒間隔で取得し、
  `data/raw/hositori/` に gzip で保存 (再取得しない)。robots.txt に制限はない。計 411 場所分 + 索引 7。
- 部屋の列があるのは**幕内だけ**。十両・幕下上位の表には部屋がない (シコ名・星取のみ)。
- `rikishi_basho_heya(basho_id, rikishi_id, heya_jp, heya_norm, shikona_jp, age, source)`:
  幕内力士の場所ごとの部屋。星取表は漢字シコ名なので、東西別に (階級名, 枚数) で番付と対応づけ、
  星取の勝敗が API 集計 (補正後) か bout と一致した行だけ採用する。`heya_jp` は略称の原文、`heya_norm` は
  確実な略称のみ正式表記に直したもの (二所関→二所ノ関、伊勢濱→伊勢ヶ濱、伊勢海→伊勢ノ海、佐渡嶽→佐渡ヶ嶽、千賀浦→千賀ノ浦、三保関→三保ヶ関、田子浦→田子ノ浦、高嶋→高島、錦嶋→錦島)。
  74 種の原文に対し正規化後も 74 種で、表記ゆれの統合 (別表記が同じ部屋にまとまる) は起きていない。他の略称が残っている可能性はある。
- `heya_change(rikishi_id, from_basho, to_basho, from_heya, to_heya)`: 幕内での連続する登場間で `heya_norm` が
  変わった箇所 (57 件・54 人)。部屋の改称・名跡変更 (例 千賀ノ浦→常盤山) や、幕内にいない間の移籍の時期のずれを含む。
  例: 宮城野→伊勢ヶ濱 (Hakunofuji, 202309→202501)。
- **増分取得**: `fetch-hositori` は現在の元号の索引 (`era/R0.html`) を毎回取り直して新しい場所を見つけ、
  既定の最終場所は `state.json` で確定済みの最新の場所。開催中・未確定の場所の星取表は取得もキャッシュもしない
  (後で更新されるため)。確定済みの場所のページは一度取得したら再取得しない。
- **その他の両者不戦敗 (日刊スポーツ 2022-07-21 の過去事例)**: 197805 の 4日目 序ノ口 川村-富士ノ浦 (川村が病気休場、富士ノ浦が遅刻) は、
  DB の同名力士 (Kawamura id 1110 / Fujinoura id 1265) が Jonidan で bout 行が無く、序ノ口に該当力士もいないため突き合わせ不能 (補正なし)。
  198503 の 1日目 序ノ口 星泉-大草 (両者腹痛) は、Hoshiizumi (6559, 集計 1-2-4) の record が 1〜4日目 absent スロット
  (不戦敗スロットではない)、Okusa (6626, 集計 5-2-0) には bout 行が無く、bout と矛盾する行が無いため補正なし。

