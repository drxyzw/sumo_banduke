"""sumo-api.com への最小限の HTTP クライアント (標準ライブラリのみ)。"""

from __future__ import annotations

import gzip
import json
import threading
import time
import urllib.error
import urllib.request

BASE_URL = "https://sumo-api.com/api"
USER_AGENT = "sumo-banzuke-data/0.1"


class SumoApi:
    def __init__(self, min_interval: float = 0.2, retries: int = 4, timeout: float = 120.0):
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self._last = 0.0
        self._lock = threading.Lock()  # 複数スレッドから共有しても全体で min_interval を守る

    def get(self, path: str) -> dict | list:
        url = f"{BASE_URL}/{path.lstrip('/')}"
        for attempt in range(self.retries + 1):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            # gzip を要求する: サーバーは帯域が細く、非圧縮だと Jonidan(約560KB)に80秒以上
            # かかるが、gzip なら約18KBで数秒で済む。
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as res:
                    body = res.read()
                    if res.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return json.loads(body)
            except (urllib.error.URLError, TimeoutError, OSError, EOFError, json.JSONDecodeError) as e:
                status = getattr(e, "code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")
