"""ローマ字のシコ名 → カタカナ (最後の手段。表記は近似で、長音などは復元できない)。"""

from __future__ import annotations

_V = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"}
_ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "s": "サシスセソ", "t": "タチツテト", "n": "ナニヌネノ", "h": "ハヒフヘホ", "m": "マミムメモ",
    "y": "ヤ-ユ-ヨ", "r": "ラリルレロ", "w": "ワ---ヲ", "g": "ガギグゲゴ", "z": "ザジズゼゾ", "d": "ダヂヅデド", "b": "バビブベボ", "p": "パピプペポ",
    "f": "ファフィフフェフォ".replace("フィフ", "フィ-").replace("フェフォ", "フェフォ"),
}
_SYL: dict[str, str] = {}
for cons, kana in _ROWS.items():
    if cons == "f":
        continue
    for v, k in zip("aiueo", kana):
        if k != "-":
            _SYL[cons + v] = k
_SYL.update({"si": "シ", "ti": "チ", "tu": "ツ", "hu": "フ", "fa": "ファ", "fi": "フィ", "fu": "フ", "fe": "フェ", "fo": "フォ",
             "ji": "ジ", "ja": "ジャ", "ju": "ジュ", "jo": "ジョ", "je": "ジェ", "la": "ラ", "li": "リ", "lu": "ル", "le": "レ", "lo": "ロ",
             "va": "ヴァ", "vi": "ヴィ", "vu": "ヴ", "ve": "ヴェ", "vo": "ヴォ", "ca": "カ", "cu": "ク", "co": "コ", "qu": "ク"})
for pre, base in (("sh", "シ"), ("ch", "チ"), ("ky", "キ"), ("gy", "ギ"), ("ny", "ニ"), ("hy", "ヒ"), ("by", "ビ"), ("py", "ピ"),
                  ("my", "ミ"), ("ry", "リ"), ("ts", "ツ"), ("dz", "ヅ"), ("zy", "ジ"), ("sy", "シ"), ("cy", "チ"), ("ty", "チ"), ("dy", "ヂ")):
    if pre in ("ts", "dz"):
        for v, k in zip("aiueo", "ツァツィツツェツォ"[0:0] or ["ツァ", "ツィ", "ツ", "ツェ", "ツォ"]):
            _SYL[pre + v] = k
        continue
    small = {"a": "ャ", "u": "ュ", "o": "ョ", "e": "ェ"}
    for v, sm in small.items():
        _SYL[pre + v] = base + sm
    _SYL[pre + "i"] = base
_KEYS = sorted(_SYL, key=len, reverse=True)
_VOWELS = "aiueo"


def romaji_to_katakana(text: str) -> str:
    """'Takakeisho' → 'タカケイショ' のように、ヘボン式に近い規則で機械的に変換する (長音は復元しない)。"""
    s = "".join(ch for ch in text.lower() if ch.isalpha() or ch in "'- ").replace("-", "").replace("'", "")
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == " ":
            i += 1
            continue
        if ch in _VOWELS:                      # 母音単独
            out.append(_V[ch])
            i += 1
            continue
        # 促音: 同じ子音が重なる (nn は撥音+n として別扱い)
        if i + 1 < len(s) and s[i] == s[i + 1] and ch not in _VOWELS and ch != "n":
            out.append("ッ")
            i += 1
            continue
        if ch == "t" and s[i:i + 3] == "tch":
            out.append("ッ")
            i += 1
            continue
        for k in _KEYS:
            if s.startswith(k, i):
                out.append(_SYL[k])
                i += len(k)
                break
        else:
            if ch == "n":                      # 母音・y が続かない n は撥音
                out.append("ン")
            elif ch == "m" and i + 1 < len(s) and s[i + 1] in "bp":
                out.append("ン")
            i += 1                              # 変換できない文字は読み飛ばす
    return "".join(out)
