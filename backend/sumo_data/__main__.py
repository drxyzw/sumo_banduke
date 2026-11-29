"""使い方 (backend/ で実行):

    python -m sumo_data fetch            # 未取得・未確定の場所だけ API から取得
    python -m sumo_data fetch --force --first 202611   # 指定範囲を強制再取得
    python -m sumo_data build            # data/raw から data/sumo.db を再構築
    python -m sumo_data update           # fetch + build
"""

from __future__ import annotations

import argparse
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    p = argparse.ArgumentParser(prog="sumo_data")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "update"):
        sp = sub.add_parser(name)
        sp.add_argument("--first", help="最初の場所 (YYYYMM)")
        sp.add_argument("--last", help="最後の場所 (YYYYMM)")
        sp.add_argument("--workers", type=int, default=4, help="並列数 (既定4)")
        sp.add_argument("--force", action="store_true", help="確定済みの場所も再取得")
    sub.add_parser("build")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()

    raw = args.data_dir / "raw"
    if args.cmd in ("fetch", "update"):
        from .fetch import FIRST_BASHO, Fetcher
        Fetcher(raw).run(first=args.first or FIRST_BASHO, last=args.last, force=args.force,
                      workers=args.workers)
    if args.cmd in ("build", "update"):
        from .build import build
        build(raw, args.data_dir / "sumo.db")


if __name__ == "__main__":
    main()
