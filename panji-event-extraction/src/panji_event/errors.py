"""Error analysis otomatis (Tahap 9 panduan)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

COLUMNS = ["Kalimat", "Gold Event", "Prediksi Model", "Jenis Error", "Multi-event"]


def event_str(tokens: Sequence[str], ev: Mapping[str, Any]) -> str:
    a = "; ".join(f"{r}={' '.join(tokens[s:e])}" for r, s, e in sorted(ev["args"], key=lambda x: x[1]))
    t = " ".join(tokens[ev["trigger"][0] : ev["trigger"][1]])
    return f"{ev['type']}: {t}" + (f" ({a})" if a else "")


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def analyze_errors(
    examples: Sequence[Mapping[str, Any]], pred_events: Sequence[Sequence[Mapping[str, Any]]]
) -> pd.DataFrame:
    """Bandingkan event gold dan prediksi; setiap ketidaksesuaian menjadi satu baris."""
    rows: list[dict[str, Any]] = []
    for i, ex in enumerate(examples):
        toks = ex["tokens"]
        sent = " ".join(toks)
        gold = {tuple(ev["trigger"]): ev for ev in ex["events"]}
        pred = {tuple(ev["trigger"]): ev for ev in pred_events[i]}

        def add(g: str, p: str, kind: str, _sent: str = sent, _multi: bool = len(gold) > 1) -> None:
            rows.append(
                {
                    "Kalimat": _sent,
                    "Gold Event": g,
                    "Prediksi Model": p,
                    "Jenis Error": kind,
                    "Multi-event": _multi,
                }
            )

        for trig, g in gold.items():
            p = pred.get(trig)
            if p is None:
                add(event_str(toks, g), "-", "Trigger tidak terdeteksi")
                continue
            gs, ps_ = event_str(toks, g), event_str(toks, p)
            if p["type"] != g["type"]:
                add(gs, ps_, "Salah event type")
            gspans = {(s, e): r for r, s, e in g["args"]}
            pspans = {(s, e): r for r, s, e in p["args"]}
            for span, role in gspans.items():
                if span in pspans:
                    if pspans[span] != role:
                        add(gs, ps_, "Salah role")
                elif any(_overlap(span, q) for q in pspans):
                    add(gs, ps_, "Batas span argumen salah")
                else:
                    add(gs, ps_, "Argumen hilang")
            for span in pspans:
                if span not in gspans and not any(_overlap(span, q) for q in gspans):
                    add(gs, ps_, "Argumen berlebih")
        for trig, p in pred.items():
            if trig not in gold:
                add("-", event_str(toks, p), "Event palsu (trigger berlebih)")
    return pd.DataFrame(rows, columns=COLUMNS)
