"""ダッシュボード用データ (frontend/data) のスキーマとサイズの検査。標準ライブラリだけで動く。"""

import csv
import json
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent.parent / "frontend" / "data"
MODELS = {"stay", "net_half", "net_fit", "region_slope", "linear", "lgbm", "rf"}


@unittest.skipUnless(DATA.exists(), "frontend/data が無い (export-dashboard 未実行)")
class ExportTest(unittest.TestCase):
    def test_files_and_size(self):
        names = {p.name for p in DATA.iterdir()}
        for f in ("metrics.csv", "timeline.csv", "slopes.csv", "importance.csv", "status.json", "explorer.json", "meta.json"):
            self.assertIn(f, names)
        total = sum(p.stat().st_size for p in DATA.iterdir())
        self.assertLess(total, 6_000_000, f"data が大きすぎる: {total}")

    def test_metrics_schema(self):
        rows = list(csv.DictReader((DATA / "metrics.csv").open(encoding="utf-8")))
        self.assertEqual(list(rows[0].keys()), ["config", "model", "division", "decade", "n", "exact", "w1", "mae", "qwk", "lwk", "k_div"])
        self.assertEqual({r["config"] for r in rows}, {"all", "r10"})
        self.assertTrue(MODELS >= {r["model"] for r in rows})
        main = [r for r in rows if r["config"] == "all"]
        self.assertEqual({r["model"] for r in main}, MODELS)           # ベースライン (region_slope を含む) も入っている
        for r in rows:
            for k in ("exact", "w1"):
                if r[k] != "":
                    self.assertTrue(0 <= float(r[k]) <= 1)
        hl = [r for r in main if r["model"] == "lgbm" and r["division"] == "Makuuchi" and r["decade"] == "all"]
        self.assertEqual(len(hl), 1)
        self.assertGreater(float(hl[0]["exact"]), 0.3)

    def test_timeline_schema(self):
        rows = list(csv.DictReader((DATA / "timeline.csv").open(encoding="utf-8")))
        self.assertEqual(list(rows[0].keys()), ["basho", "division", "model", "n", "exact", "w1", "mae"])
        self.assertEqual({r["division"] for r in rows}, {"Makuuchi", "Juryo", "Makushita", "all"})
        self.assertGreater(len({r["basho"] for r in rows}), 300)

    def test_explorer_integrity(self):
        e = json.loads((DATA / "explorer.json").read_text(encoding="utf-8"))
        self.assertEqual(e["fields_slot"], ["slot", "actual"])
        self.assertEqual(e["fields_pred"], ["slot", "player"])
        self.assertGreater(len(e["basho"]), 300)
        for b in e["basho"][:: max(1, len(e["basho"]) // 20)]:
            n = len(b["p"])
            for s in b["s"]:
                self.assertTrue(0 <= s[1] < n, b["b"])
            for m in ("lgbm", "linear"):
                self.assertGreaterEqual(len(b["q"][m]), 55, b["b"])           # 予想した幕内+十両の全行が出る (実際の人数より多くても欠けない)
                self.assertTrue(all(0 <= q[1] < n for q in b["q"][m]), b["b"])
            for p in b["p"]:
                self.assertEqual(len(p), len(e["fields_player"]))
        last = e["basho"][-1]["s"]
        self.assertTrue(any(s[0].startswith("M") for s in last) and any(s[0].startswith("J") for s in last))

    def test_status_and_meta(self):
        s = json.loads((DATA / "status.json").read_text(encoding="utf-8"))
        for k in ("order_hypothesis", "order_exceptions", "kadoban", "special_return", "promotion", "yokozuna_stays"):
            self.assertIn(k, s)
        for k in ("Yokozuna_A", "Yokozuna_B", "Yokozuna_C", "Ozeki_A", "Ozeki_B", "Ozeki_C"):
            self.assertIn(k, s["order_hypothesis"])
            self.assertEqual(s["order_hypothesis"][k]["by_decade"][-1]["decade"][-1], "s")
        self.assertTrue({e["rule"] for e in s["order_exceptions"]} <= {"A", "B", "C"})
        for e in s["order_exceptions"]:          # 力士ごとの内訳は実際の順に並び、勝ち星が wins と一致する
            self.assertEqual([d["name"] for d in e["detail"]], e["actual"])
            self.assertEqual({d["name"]: d["wins"] for d in e["detail"]}, e["wins"])
        self.assertEqual(s["kadoban"][-1]["decade"], "all")
        m = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
        self.assertGreater(m["evaluated_rows"], 200_000)


CSV = Path(__file__).resolve().parent.parent / "covid_absences.csv"


class CovidCsvTest(unittest.TestCase):
    def test_covid_absences_csv(self):
        rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
        self.assertEqual(list(rows[0]), ["basho_id", "rikishi_id", "heya", "start_day", "source", "note"])
        keys = [(r["basho_id"], r["rikishi_id"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)), "同じ場所・力士の行が重複している")
        count = {}
        for r in rows:
            count[r["basho_id"]] = count.get(r["basho_id"], 0) + 1
            self.assertGreaterEqual(int(r["start_day"]), 1)
            self.assertLessEqual(int(r["start_day"]), 15)
            self.assertTrue(r["source"])
        # 報道の人数と照合できる場所 (玉ノ井 28、尾上+山響 28、宮城野 18、尾上 13)
        for b, n in (("202009", 28), ("202103", 28), ("202109", 18), ("202203", 13)):
            self.assertEqual(count[b], n, b)
        # 現在の一覧の場所ごとの件数 (一覧を作り直したときは、報道・取組との照合をやり直して数字を更新する)
        for b, n in (("202101", 66), ("202201", 18), ("202205", 4), ("202207", 154)):
            self.assertEqual(count[b], n, b)
        self.assertEqual(sorted(count), ["202009", "202101", "202103", "202109", "202201", "202203", "202205", "202207"])
        # 外した力士: 富咲 (伊勢ヶ濱部屋の弟子)、小野藤 (宮城野部屋でない)、安西 (鳴戸部屋、集団休場の前の5日目から休場)
        for k in (("202101", "3194"), ("202101", "683"), ("202207", "244")):
            self.assertNotIn(k, keys)
        # 休場数が 0 でも、最後の出場のあとに不戦敗の行がある幕下以下の力士 (追手風 159、伊勢ノ海 144、芝田山 182、片男波 488、八角 27) は入る
        for k in (("202101", "357"), ("202207", "61"), ("202207", "168"), ("202207", "159"), ("202207", "144"), ("202207", "182"), ("202207", "488"), ("202207", "27")):
            self.assertIn(k, keys)
        self.assertNotIn("朝日山", {r["heya"] for r in rows})
        self.assertIn(("202207", "26"), keys)        # 御嶽海 (出羽海部屋 7日目から)


if __name__ == "__main__":
    unittest.main()
