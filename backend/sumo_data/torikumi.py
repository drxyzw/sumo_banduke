"""/api/basho/{id}/torikumi/{division}/{day} のキャッシュ取得 (banzuke の record とは別エンドポイント)。

W-L 補正の証拠集めにだけ使う。必要な (場所, 階級, 日) だけを取得し data/raw/torikumi/ に保存する。
"""

from __future__ import annotations

from pathlib import Path

from .api import SumoApi
from .fetch import _write_json, read_json


def get_torikumi(api: SumoApi, raw: Path, basho: str, division: str, day: int) -> list[dict]:
    p = raw / "torikumi" / basho / division / f"{day}.json.gz"
    if p.exists():
        data = read_json(p)
    else:
        data = api.get(f"basho/{basho}/torikumi/{division}/{day}")
        _write_json(p, data)
    return data.get("torikumi") or []


def bouts_of(torikumi: list[dict], rikishi_id: int) -> list[dict]:
    return [t for t in torikumi if rikishi_id in (t.get("eastId"), t.get("westId"))]
