"""API 以外の外部サイトを丁寧に取得するための小さなキャッシュ付きクライアント。

- User-Agent は汎用 (個人情報なし)。サイトごとに最低 min_interval 秒あける。
- 取得した生バイト列は data/raw/<source>/ に gzip で保存し、二度と取得しない。
"""

from __future__ import annotations

import gzip
import threading
import time
import urllib.request
from pathlib import Path

USER_AGENT = "sumo-banzuke-data/0.1"


class CachedSite:
    def __init__(self, base_url: str, cache_dir: Path, min_interval: float = 3.0, timeout: float = 60.0):
        self.base = base_url.rstrip("/") + "/"
        self.dir = cache_dir
        self.min_interval = min_interval
        self.timeout = timeout
        self._last = 0.0
        self._lock = threading.Lock()

    def path_for(self, rel: str) -> Path:
        return self.dir / (rel.strip("/").replace("/", "__") + ".gz")

    def get_bytes(self, rel: str, refresh: bool = False) -> bytes:
        p = self.path_for(rel)
        if p.exists() and not refresh:
            return gzip.decompress(p.read_bytes())
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(self.base + rel.lstrip("/"), headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as res:
                    body = res.read()
            finally:
                self._last = time.monotonic()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(body))
        tmp.replace(p)
        return body

    def get_text(self, rel: str, encoding: str, refresh: bool = False) -> str:
        return self.get_bytes(rel, refresh).decode(encoding, "replace")
