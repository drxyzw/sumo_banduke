"""使い方 (backend/ で実行):

    python -m prepare_data fetch            # 未取得・未確定の場所だけ API から取得
    python -m prepare_data fetch --force --first 202611   # 指定範囲を強制再取得
    python -m prepare_data build            # data/raw から data/sumo.db を再構築
    python -m prepare_data update           # fetch + build
"""

from __future__ import annotations

import argparse
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    p = argparse.ArgumentParser(prog="prepare_data")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "update"):
        sp = sub.add_parser(name)
        sp.add_argument("--first", help="最初の場所 (YYYYMM)")
        sp.add_argument("--last", help="最後の場所 (YYYYMM)")
        sp.add_argument("--workers", type=int, default=4, help="並列数 (既定4)")
        sp.add_argument("--force", action="store_true", help="確定済みの場所も再取得")
    sub.add_parser("build")
    hp = sub.add_parser("fetch-hositori", help="sumo-hositori.com の星取表 (部屋情報) を取得してキャッシュ")
    hp.add_argument("--interval", type=float, default=3.0, help="リクエスト間隔(秒), 既定3")
    hp.add_argument("--first", default="195803")
    hp.add_argument("--last", default=None, help="既定: state.json で確定済みの最新の場所")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()

    raw = args.data_dir / "raw"
    if args.cmd in ("fetch", "update"):
        from .fetch import FIRST_BASHO, Fetcher
        Fetcher(raw).run(first=args.first or FIRST_BASHO, last=args.last, force=args.force,
                      workers=args.workers)
    if args.cmd == "fetch-hositori":
        import json

        from .hositori import Hositori, hositori_targets
        h = Hositori(raw, min_interval=args.interval)
        idx = h.index(refresh=True)  # 現在の元号の索引は毎回取り直す (新しい場所の発見)
        state = json.loads((raw / "state.json").read_text()) if (raw / "state.json").exists() else {"final": []}
        final = set(state["final"])
        last = args.last or max(final, default=args.first)  # 既定: 確定済みの最新の場所
        todo = hositori_targets(idx, final, args.first, last)
        for n, b in enumerate(todo, 1):
            try:
                h.site.get_bytes(idx[b])  # キャッシュ済みなら通信しない
                print(f"[{n}/{len(todo)}] {b} {idx[b]}", flush=True)
            except Exception as e:  # 次回の実行で再試行される
                print(f"[{n}/{len(todo)}] {b} ERROR {e!r}", flush=True)
    if args.cmd in ("build", "update"):
        from .build import build
        build(raw, args.data_dir / "sumo.db")


if __name__ == "__main__":
    main()
