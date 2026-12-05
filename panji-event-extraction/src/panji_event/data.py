"""Pemuatan anotasi JSONL, konversi ke label BIO, dan pembagian data."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from panji_event.text import TRG_CLOSE, TRG_OPEN, find_all, tokenize

Example = dict[str, Any]
Instance = dict[str, Any]


class DataFormatError(ValueError):
    """Berkas anotasi tidak sesuai format."""


# --------------------------------------------------------------------------- pemuatan
def validate_record(rec: Any, where: str) -> None:
    if not isinstance(rec, dict) or not isinstance(rec.get("text"), str) or not rec["text"].strip():
        raise DataFormatError(f"{where}: objek harus punya 'text' (string tidak kosong)")
    events = rec.get("events", [])
    if not isinstance(events, list):
        raise DataFormatError(f"{where}: 'events' harus berupa list")
    for k, ev in enumerate(events):
        if not isinstance(ev, dict) or not ev.get("trigger") or not ev.get("event_type"):
            raise DataFormatError(f"{where}: events[{k}] wajib punya 'trigger' dan 'event_type'")
        args = ev.get("arguments", [])
        if not isinstance(args, list):
            raise DataFormatError(f"{where}: events[{k}].arguments harus berupa list")
        for m, a in enumerate(args):
            if not isinstance(a, dict) or not a.get("text") or not a.get("role"):
                raise DataFormatError(f"{where}: events[{k}].arguments[{m}] wajib punya 'text' dan 'role'")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataFormatError(f"{path}:{n}: JSON tidak valid ({exc})") from exc
            validate_record(rec, f"{path}:{n}")
            rows.append(rec)
    if not rows:
        raise DataFormatError(f"{path}: berkas kosong")
    return rows


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def count_annotations(rows: Sequence[Mapping[str, Any]]) -> int:
    """Jumlah butir anotasi (trigger + argumen) untuk menghitung rasio warning konversi."""
    return sum(
        len(r.get("events", [])) + sum(len(e.get("arguments", [])) for e in r.get("events", [])) for r in rows
    )


# --------------------------------------------------------------------------- konversi
def convert_example(ex: Mapping[str, Any], spelling_map: Mapping[str, str] | None = None) -> Example:
    """Anotasi teks -> token + event dengan indeks token [mulai, akhir).

    Frasa yang gagal dicocokkan dicatat di `warnings`. Frasa argumen yang muncul berkali-kali
    dipilih yang terdekat dengan trigger.
    """
    tokens = tokenize(ex["text"], spelling_map)
    warns: list[str] = []
    events: list[dict[str, Any]] = []
    used: set[int] = set()
    for ev in ex.get("events", []):
        trig = tokenize(ev["trigger"], spelling_map)
        cands = [s for s in find_all(tokens, trig) if s not in used]
        if not cands:
            warns.append(f"trigger '{ev['trigger']}' tidak ditemukan di: {ex['text']}")
            continue
        ts = cands[0]
        te = ts + len(trig)
        used.add(ts)
        args: list[tuple[str, int, int]] = []
        for a in ev.get("arguments", []):
            ph = tokenize(a["text"], spelling_map)
            c = find_all(tokens, ph)
            if not c:
                warns.append(f"argumen '{a['text']}' tidak ditemukan di: {ex['text']}")
                continue
            s = min(c, key=lambda x: abs(x - ts))
            e = s + len(ph)
            if s < te and e > ts:
                warns.append(f"argumen '{a['text']}' menimpa trigger '{ev['trigger']}'")
                continue
            args.append((a["role"], s, e))
        events.append({"type": ev["event_type"], "trigger": (ts, te), "args": args})
    return {
        "doc_id": ex.get("doc_id"),
        "text": ex["text"],
        "tokens": tokens,
        "events": events,
        "warnings": warns,
    }


def convert_corpus(
    rows: Sequence[Mapping[str, Any]], spelling_map: Mapping[str, str] | None = None
) -> list[Example]:
    examples = [convert_example(r, spelling_map) for r in rows]
    for i, ex in enumerate(examples):
        if not ex["doc_id"]:
            ex["doc_id"] = f"kalimat_{i}"
    return examples


def spans_to_bio(n: int, spans: Sequence[tuple[str, int, int]]) -> tuple[list[str], int]:
    """Span (label, mulai, akhir) -> tag BIO. Span yang bertabrakan dilewati dan dihitung."""
    tags = ["O"] * n
    conflicts = 0
    for lab, s, e in sorted(spans, key=lambda x: (x[1], -(x[2] - x[1]))):
        if any(t != "O" for t in tags[s:e]):
            conflicts += 1
            continue
        tags[s] = f"B-{lab}"
        for j in range(s + 1, e):
            tags[j] = f"I-{lab}"
    return tags, conflicts


def make_trigger_instance(ex: Mapping[str, Any]) -> Instance:
    spans = [(ev["type"], ev["trigger"][0], ev["trigger"][1]) for ev in ex["events"]]
    labels, _ = spans_to_bio(len(ex["tokens"]), spans)
    return {"tokens": ex["tokens"], "labels": labels}


def make_arg_instance(
    tokens: Sequence[str],
    trig_span: tuple[int, int],
    trig_type: str,
    use_marker: bool = True,
    args: Sequence[tuple[str, int, int]] | None = None,
) -> Instance:
    """Satu instans argumen per event. `use_marker` -> trigger diapit [TRG] ... [/TRG]."""
    s, e = trig_span
    if use_marker:
        toks = [*tokens[:s], TRG_OPEN, *tokens[s:e], TRG_CLOSE, *tokens[e:]]
        orig_idx = [*range(s), -1, *range(s, e), -1, *range(e, len(tokens))]

        def pos(i: int) -> int:
            return i + (i >= s) + (i >= e)
    else:
        toks = list(tokens)
        orig_idx = list(range(len(tokens)))

        def pos(i: int) -> int:
            return i

    spans = [(role, pos(a), pos(b - 1) + 1) for role, a, b in (args or [])]
    labels, _ = spans_to_bio(len(toks), spans)
    return {
        "tokens": toks,
        "labels": labels,
        "orig_idx": orig_idx,
        "trigger_type": trig_type,
        "trig": (pos(s), pos(e - 1) + 1),
        "trigger_orig": (s, e),
    }


def build_task_data(
    examples: Sequence[Mapping[str, Any]], use_marker: bool = True
) -> tuple[list[Instance], list[Instance]]:
    trig: list[Instance] = []
    arg: list[Instance] = []
    for i, ex in enumerate(examples):
        trig.append(make_trigger_instance(ex))
        for ev in ex["events"]:
            inst = make_arg_instance(ex["tokens"], ev["trigger"], ev["type"], use_marker, ev["args"])
            inst["ex_i"] = i
            arg.append(inst)
    return trig, arg


def label_list(instances: Sequence[Mapping[str, Any]]) -> list[str]:
    types = sorted({lab[2:] for i in instances for lab in i["labels"] if lab != "O"})
    return ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]


# --------------------------------------------------------------------------- split
def group_split(
    examples: Sequence[Example], ratios: Sequence[float] = (0.7, 0.15, 0.15), seed: int = 42
) -> tuple[list[Example], list[Example], list[Example]]:
    """Split per cerita (doc_id): kalimat dari cerita yang sama tidak tersebar ke train dan test."""
    groups = sorted({ex["doc_id"] for ex in examples})
    if len(groups) < 3:
        raise ValueError("Butuh minimal 3 doc_id untuk split train/dev/test.")
    random.Random(seed).shuffle(groups)
    n = len(groups)
    n_dev = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    test_g, dev_g = set(groups[:n_test]), set(groups[n_test : n_test + n_dev])
    train_g = set(groups[n_test + n_dev :])
    if not train_g:
        raise ValueError("Jumlah doc_id terlalu sedikit untuk rasio split yang diminta.")

    def pick(gs: set[str]) -> list[Example]:
        return [ex for ex in examples if ex["doc_id"] in gs]

    return pick(train_g), pick(dev_g), pick(test_g)
