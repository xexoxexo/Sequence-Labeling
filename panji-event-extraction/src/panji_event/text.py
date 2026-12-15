"""Tokenisasi dan utilitas teks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

TRG_OPEN = "[TRG]"
TRG_CLOSE = "[/TRG]"

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*|[^\w\s]", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str, spelling_map: Mapping[str, str] | None = None) -> list[str]:
    """Pisahkan teks menjadi kata dan tanda baca; opsional normalisasi ejaan per kata."""
    tokens = _TOKEN_RE.findall(text)
    if spelling_map:
        tokens = [spelling_map.get(t.lower(), t) for t in tokens]
    return tokens


def find_all(tokens: Sequence[str], phrase: Sequence[str]) -> list[int]:
    """Indeks awal semua kemunculan `phrase` di `tokens` (tanpa membedakan huruf besar/kecil)."""
    n = len(phrase)
    if n == 0:
        return []
    low = [t.lower() for t in tokens]
    ph = [t.lower() for t in phrase]
    return [i for i in range(len(tokens) - n + 1) if low[i : i + n] == ph]


def split_sentences(text: str) -> list[str]:
    """Pemisah kalimat sederhana berbasis tanda akhir kalimat.

    Keterbatasan: singkatan seperti "Dr." akan memotong kalimat; untuk teks sumber dengan
    banyak singkatan, segmentasikan kalimat pada tahap preprocessing korpus.
    """
    return [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
