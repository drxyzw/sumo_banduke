"""sumo-api.com の生データをローカル (data/raw) にキャッシュする。

確定済みの場所 (終了済み、または中止・データなし) は一度保存したら二度と取得しない。
進行中・未確定の場所だけを次回の実行で取り直す。
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .api import SumoApi

DIVISIONS = ["Makuuchi", "Juryo", "Makushita", "Sandanme", "Jonidan", "Jonokuchi"]
FIRST_BASHO = "195803"  # sumo-api.com で番付が取得できる最初の場所
BASHO_MONTHS = (1, 3, 5, 7, 9, 11)
# 場所終了後、API 側のデータが揃うまでの猶予
SETTLE_DAYS = 2
# 開催されなかった (API にデータが無い) 場所。これ以外のデータなし場所は確定扱いにせず次回再取得する。
KNOWN_CANCELLED = {"201103", "202005"}


def next_basho(today: dt.date) -> str:
    """今日より後に始まる (月が今月より後の) 次の場所。番付は開催約2週間前に公開される。"""
    ym = today.strftime("%Y%m")
    for year in (today.year, today.year + 1):
        for m in BASHO_MONTHS:
            b = f"{year}{m:02d}"
            if b > ym:
                return b
    raise AssertionError("unreachable")


def basho_ids(first: str, last: str) -> list[str]:
    ids = []
    for year in range(int(first[:4]), int(last[:4]) + 1):
        for m in BASHO_MONTHS:
            b = f"{year}{m:02d}"
            if first <= b <= last:
                ids.append(b)
    return ids


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def read_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _parse_date(s: str | None) -> dt.date | None:
    if not s or s.startswith("0001-"):
        return None
    return dt.date.fromisoformat(s[:10])


def is_final(basho_id: str, meta: dict, today: dt.date) -> bool:
    """この場所のデータがもう変わらないとみなせるか。"""
    end = _parse_date(meta.get("endDate"))
    if end is not None:
        return end + dt.timedelta(days=SETTLE_DAYS) < today
    # データのない場所: 既知の中止場所だけ確定。それ以外 (未公開・取得漏れ) は次回再試行する。
    return basho_id in KNOWN_CANCELLED


class Fetcher:
    def __init__(self, raw_dir: Path, api: SumoApi | None = None, today: dt.date | None = None):
        self.raw = raw_dir
        self.api = api or SumoApi()
        self.today = today or dt.date.today()
        self.state_path = raw_dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"final": []}
        self.final = set(self.state["final"])
        self._lock = threading.Lock()

    def _save_state(self) -> None:
        with self._lock:
            self.state["final"] = sorted(self.final)
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1))
            tmp.replace(self.state_path)

    def fetch_basho(self, basho_id: str, force: bool = False) -> str:
        if basho_id in self.final and not force:
            return "cached"
        meta = self.api.get(f"basho/{basho_id}")
        _write_json(self.raw / "basho" / f"{basho_id}.json.gz", meta)
        has_data = bool(meta.get("date")) and _parse_date(meta.get("endDate")) is not None
        if has_data:
            # 6階級すべて取得できてから一括で置き換える (部分的な場所ディレクトリを残さない)
            final_dir = self.raw / "banzuke" / basho_id
            tmp_dir = final_dir.with_name(basho_id + ".tmp")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            for div in DIVISIONS:
                data = self.api.get(f"basho/{basho_id}/banzuke/{div}")
                _write_json(tmp_dir / f"{div}.json.gz", data)
            shutil.rmtree(final_dir, ignore_errors=True)
            tmp_dir.rename(final_dir)
        if is_final(basho_id, meta, self.today):
            with self._lock:
                self.final.add(basho_id)
        self._save_state()
        return "fetched" if has_data else "empty"

    def fetch_rikishis(self) -> int:
        """力士マスタ (引退力士含む) は毎回取り直す (部屋・身長体重などが更新されるため)。"""
        out = self.raw / "rikishis"
        records, skip, limit = [], 0, 1000
        while True:
            page = self.api.get(f"rikishis?intai=true&limit={limit}&skip={skip}")
            recs = page.get("records") or []
            records.extend(recs)
            skip += len(recs)
            if not recs or skip >= page.get("total", 0):
                break
        _write_json(out / "rikishis.json.gz", records)
        return len(records)

    def run(self, first: str = FIRST_BASHO, last: str | None = None, force: bool = False,
            log=print, workers: int = 4) -> None:
        # 次の場所まで含める: 番付は開催前に公開され、予測にはそれが欲しい。
        # 終了日+2日を過ぎるまで確定扱いにならないので、公開前の空応答や途中の番付が固定されることはない。
        last = last or next_basho(self.today)
        todo = [b for b in basho_ids(first, last) if force or b not in self.final]
        log(f"対象 {len(todo)} 場所 (workers={workers})")
        done = 0
        # 場所単位で並列化。完了した場所は即 state.json に確定として記録されるので、
        # 中断しても完了済みの場所は次回スキップされる (失われるのは実行中の最大 workers 場所分)。
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self.fetch_basho, b, force): b for b in todo}
            for fut in as_completed(futs):
                b = futs[fut]
                done += 1
                try:
                    status = fut.result()
                except Exception as e:  # 1場所の失敗で全体を止めない。次回再実行で拾う
                    log(f"[{done}/{len(todo)}] {b}: ERROR {e!r}")
                    continue
                log(f"[{done}/{len(todo)}] {b}: {status}{'' if b in self.final else ' (未確定: 次回再取得)'}")
        n = self.fetch_rikishis()
        log(f"rikishis: {n}")
