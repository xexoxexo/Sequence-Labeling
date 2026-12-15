"""Pembangkit korpus DUMMY bertema Panji, hanya untuk uji pipeline dan CI.

Data ini dibangkitkan dari templat kalimat sehingga banyak kalimat berulang antar-split dan
skor model hampir pasti mendekati 1.0. JANGAN dipakai untuk menarik kesimpulan ilmiah.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable
from typing import Any

from panji_event.data import write_jsonl

TOKOH = ["Raden Panji", "Dewi Sekartaji", "Raden Inu", "Dewi Candrakirana", "Prabu Klana"]
LOKASI = ["Jenggala", "Kediri", "Daha", "Ngurawan", "Gegelang"]
TEMPAT = ["hutan", "taman", "pertapaan", "desa"]
KELOMPOK = ["prajurit", "pengawal", "utusan"]
OBJEK = ["surat", "pusaka", "keris"]
WAKTU = ["Keesokan hari", "Pagi itu"]

Spec = tuple[str, list[dict[str, Any]]]


def _ev(trigger: str, etype: str, args: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "trigger": trigger,
        "event_type": etype,
        "arguments": [{"text": t, "role": r} for t, r in args],
    }


def _berangkat_cari(r: random.Random) -> Spec:
    a, b = r.sample(TOKOH, 2)
    l1, l2 = r.sample(LOKASI, 2)
    return (
        f"{a} berangkat dari {l1} ke {l2} untuk mencari {b}.",
        [
            _ev(
                "berangkat",
                "MOVEMENT",
                [(a, "Agent"), (l1, "Source"), (l2, "Destination"), (f"mencari {b}", "Purpose")],
            ),
            _ev("mencari", "SEARCH", [(a, "Agent"), (b, "Theme")]),
        ],
    )


def _pergi(r: random.Random) -> Spec:
    a, lok = r.choice(TOKOH), r.choice(LOKASI)
    return f"{a} pergi ke {lok}.", [_ev("pergi", "MOVEMENT", [(a, "Agent"), (lok, "Destination")])]


def _bertemu(r: random.Random) -> Spec:
    a, b = r.sample(TOKOH, 2)
    p = r.choice(TEMPAT)
    return f"{a} bertemu {b} di {p}.", [
        _ev("bertemu", "MEETING", [(a, "Agent"), (b, "Patient"), (p, "Location")])
    ]


def _menyamar(r: random.Random) -> Spec:
    a, lok = r.choice(TOKOH), r.choice(LOKASI)
    return (
        f"{a} menyamar sebagai abdi di {lok}.",
        [_ev("menyamar", "DISGUISE", [(a, "Agent"), (lok, "Location")])],
    )


def _ganti_nama(r: random.Random) -> Spec:
    a, lok = r.choice(TOKOH), r.choice(LOKASI)
    return f"{a} berganti nama di {lok}.", [
        _ev("berganti nama", "DISGUISE", [(a, "Agent"), (lok, "Location")])
    ]


def _serang(r: random.Random) -> Spec:
    a, g = r.choice(TOKOH), r.choice(KELOMPOK)
    return (
        f"{a} menyerang {g} pada malam hari.",
        [_ev("menyerang", "CONFLICT", [(a, "Agent"), (g, "Patient"), ("malam hari", "Time")])],
    )


def _titah(r: random.Random) -> Spec:
    a, g, lok = r.choice(TOKOH), r.choice(KELOMPOK), r.choice(LOKASI)
    return (
        f"{a} menitahkan {g} untuk berangkat ke {lok}.",
        [
            _ev(
                "menitahkan",
                "COMMAND_ORDER",
                [(a, "Agent"), (g, "Recipient"), (f"berangkat ke {lok}", "Purpose")],
            ),
            _ev("berangkat", "MOVEMENT", [(g, "Agent"), (lok, "Destination")]),
        ],
    )


def _rindu(r: random.Random) -> Spec:
    a, b = r.sample(TOKOH, 2)
    return f"{a} sangat rindu kepada {b}.", [_ev("rindu", "EMOTION_STATE", [(a, "Agent"), (b, "Patient")])]


def _menikah(r: random.Random) -> Spec:
    a, b = r.sample(TOKOH, 2)
    lok = r.choice(LOKASI)
    return (
        f"{a} menikah dengan {b} di {lok}.",
        [_ev("menikah", "MARRIAGE_RELATION", [(a, "Agent"), (b, "Patient"), (lok, "Location")])],
    )


def _ditemukan(r: random.Random) -> Spec:
    b, p = r.choice(TOKOH), r.choice(TEMPAT)
    return f"{b} ditemukan di {p}.", [_ev("ditemukan", "DISCOVERY", [(b, "Theme"), (p, "Location")])]


def _kuda(r: random.Random) -> Spec:
    a, lok = r.choice(TOKOH), r.choice(LOKASI)
    return (
        f"{a} berangkat menunggang kuda ke {lok}.",
        [_ev("berangkat", "MOVEMENT", [(a, "Agent"), ("kuda", "Instrument"), (lok, "Destination")])],
    )


def _tiba(r: random.Random) -> Spec:
    w, a, lok = r.choice(WAKTU), r.choice(TOKOH), r.choice(LOKASI)
    return f"{w}, {a} tiba di {lok}.", [
        _ev("tiba", "MOVEMENT", [(w, "Time"), (a, "Agent"), (lok, "Destination")])
    ]


def _mencari(r: random.Random) -> Spec:
    a, b = r.sample(TOKOH, 2)
    p = r.choice(TEMPAT)
    return f"{a} mencari {b} di {p}.", [
        _ev("mencari", "SEARCH", [(a, "Agent"), (b, "Theme"), (p, "Location")])
    ]


def _utus(r: random.Random) -> Spec:
    a, g, o, lok = r.choice(TOKOH), r.choice(KELOMPOK), r.choice(OBJEK), r.choice(LOKASI)
    return (
        f"{a} mengutus {g} membawa {o} ke {lok}.",
        [
            _ev("mengutus", "COMMUNICATION", [(a, "Agent"), (g, "Recipient")]),
            _ev("membawa", "MOVEMENT", [(g, "Agent"), (o, "Theme"), (lok, "Destination")]),
        ],
    )


def _tanpa_event(r: random.Random) -> Spec:
    lok = r.choice(LOKASI)
    return r.choice([f"Bulan bersinar terang di atas {lok}.", "Para dayang menari di halaman istana."]), []


TEMPLATES: list[Callable[[random.Random], Spec]] = [
    _berangkat_cari,
    _pergi,
    _bertemu,
    _menyamar,
    _ganti_nama,
    _serang,
    _titah,
    _rindu,
    _menikah,
    _ditemukan,
    _kuda,
    _tiba,
    _mencari,
    _utus,
    _tanpa_event,
]


def make_dummy_corpus(n_sentences: int = 240, per_story: int = 8, seed: int = 42) -> list[dict[str, Any]]:
    r = random.Random(seed)
    rows = []
    for i in range(n_sentences):
        text, events = r.choice(TEMPLATES)(r)
        rows.append({"doc_id": f"cerita_{i // per_story:03d}", "text": text, "events": events})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bangkitkan korpus DUMMY (hanya untuk uji pipeline).")
    ap.add_argument("--out", default="data/sample/panji_dummy_corpus.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    write_jsonl(make_dummy_corpus(args.n, seed=args.seed), args.out)
    print(f"Menulis {args.n} kalimat DUMMY ke {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
