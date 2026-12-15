"""Metrik span-level untuk trigger, argumen, dan event end-to-end."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from seqeval.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import cohen_kappa_score

from panji_event.data import convert_example, make_trigger_instance

Event = Mapping[str, Any]


def collapse(seqs: Sequence[Sequence[str]], name: str = "X") -> list[list[str]]:
    """Hilangkan jenis label (B-MOVEMENT -> B-X) untuk metrik 'identification'."""
    return [["O" if lab == "O" else f"{lab[0]}-{name}" for lab in s] for s in seqs]


def sl_scores(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> dict[str, float]:
    return {
        "P": float(precision_score(gold, pred, zero_division=0)),
        "R": float(recall_score(gold, pred, zero_division=0)),
        "F1": float(f1_score(gold, pred, zero_division=0)),
    }


def bio_to_spans(labels: Sequence[str]) -> list[tuple[str, int, int]]:
    """Tag BIO -> [(tipe, mulai, akhir)]; 'I-' tanpa 'B-' diperlakukan sebagai awal span."""
    spans: list[tuple[str, int, int]] = []
    typ: str | None = None
    start = 0
    for i, lab in enumerate([*labels, "O"]):
        if lab == "O":
            if typ is not None:
                spans.append((typ, start, i))
                typ = None
        elif lab.startswith("B-") or typ is None or lab[2:] != typ:
            if typ is not None:
                spans.append((typ, start, i))
            typ, start = lab[2:], i
    return spans


def event_key(ev: Event) -> tuple:
    return (ev["type"], tuple(ev["trigger"]), tuple(sorted((r, s, e) for r, s, e in ev["args"])))


def set_prf(gold: set, pred: set) -> dict[str, float]:
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0}


def evaluate_end_to_end(
    gold_examples: Sequence[Mapping[str, Any]], pred_events: Sequence[Sequence[Event]]
) -> dict[str, dict[str, float]]:
    """P/R/F1 untuk trigger, trigger+tipe, argumen-terhadap-trigger, dan event penuh."""
    gold: dict[str, set] = {k: set() for k in ("trig", "trig_cls", "arg", "event")}
    pred: dict[str, set] = {k: set() for k in gold}
    for store, evs_per_ex in ((gold, [ex["events"] for ex in gold_examples]), (pred, pred_events)):
        for i, evs in enumerate(evs_per_ex):
            for ev in evs:
                store["trig"].add((i, tuple(ev["trigger"])))
                store["trig_cls"].add((i, ev["type"], tuple(ev["trigger"])))
                for a in ev["args"]:
                    store["arg"].add((i, tuple(ev["trigger"]), tuple(a)))
                store["event"].add((i, *event_key(ev)))
    return {k: set_prf(gold[k], pred[k]) for k in gold}


def iaa_report(ann_a: Sequence[Mapping[str, Any]], ann_b: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Kesepakatan dua annotator atas kalimat yang sama (urutan baris harus sama)."""
    if len(ann_a) != len(ann_b):
        raise ValueError("Kedua anotasi harus memuat jumlah kalimat yang sama.")
    a = [convert_example(x) for x in ann_a]
    b = [convert_example(x) for x in ann_b]
    ta = [make_trigger_instance(x)["labels"] for x in a]
    tb = [make_trigger_instance(x)["labels"] for x in b]
    kappa = cohen_kappa_score([lab for s in ta for lab in s], [lab for s in tb for lab in s])
    ea = {(i, *event_key(ev)) for i, x in enumerate(a) for ev in x["events"]}
    eb = {(i, *event_key(ev)) for i, x in enumerate(b) for ev in x["events"]}
    return {
        "kappa_trigger_token": round(float(kappa), 3),
        "f1_trigger_tipe": round(float(f1_score(ta, tb, zero_division=0)), 3),
        "f1_event_penuh": round(set_prf(ea, eb)["F1"], 3),
    }
