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


if __name__ == "__main__":
    unittest.main()
