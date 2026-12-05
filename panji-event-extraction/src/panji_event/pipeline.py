"""Pipeline inferensi dua tahap: trigger -> argumen per trigger -> event."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from panji_event.data import make_arg_instance
from panji_event.metrics import bio_to_spans
from panji_event.persistence import read_and_verify_manifest, write_manifest
from panji_event.text import split_sentences, tokenize

log = logging.getLogger(__name__)


class Tagger(Protocol):
    kind: str

    def predict(self, insts: Sequence[Mapping[str, Any]]) -> list[list[str]]: ...
    def save(self, directory: str | Path) -> None: ...


def predict_events(
    trigger_tagger: Tagger, arg_tagger: Tagger, examples: Sequence[Mapping[str, Any]], use_marker: bool = True
) -> list[list[dict[str, Any]]]:
    """Event per kalimat: {"type", "trigger": (s, e), "args": [(role, s, e)]} dalam indeks token asli."""
    trig_pred = trigger_tagger.predict([{"tokens": ex["tokens"]} for ex in examples])
    insts: list[dict[str, Any]] = []
    refs: list[tuple[int, str, tuple[int, int]]] = []
    out: list[list[dict[str, Any]]] = [[] for _ in examples]
    for i, (ex, labs) in enumerate(zip(examples, trig_pred, strict=True)):
        for typ, s, e in bio_to_spans(labs):
            insts.append(make_arg_instance(ex["tokens"], (s, e), typ, use_marker, args=None))
            refs.append((i, typ, (s, e)))
    arg_pred = arg_tagger.predict(insts) if insts else []
    for inst, labs, (i, typ, trig) in zip(insts, arg_pred, refs, strict=True):
        args = []
        for role, ms, me in bio_to_spans(labs):
            orig = [inst["orig_idx"][j] for j in range(ms, me) if inst["orig_idx"][j] >= 0]
            if orig:
                args.append((role, min(orig), max(orig) + 1))
        out[i].append({"type": typ, "trigger": trig, "args": args})
    return out


@dataclass
class EventExtractor:
    """Pembungkus kedua tagger + metadata; satu objek ini yang disimpan/dimuat dan dilayani API."""

    trigger_tagger: Tagger
    arg_tagger: Tagger
    use_marker: bool = True
    trigger_labels: list[str] = field(default_factory=list)
    arg_labels: list[str] = field(default_factory=list)
    spelling_map: dict[str, str] = field(default_factory=dict)
    run_info: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return self.trigger_tagger.kind

    def predict_events(self, examples: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
        return predict_events(self.trigger_tagger, self.arg_tagger, examples, self.use_marker)

    def extract_sentence(self, sentence: str) -> dict[str, Any]:
        tokens = tokenize(sentence, self.spelling_map)
        if not tokens:
            return {"sentence": sentence, "events": []}
        evs = self.predict_events([{"tokens": tokens}])[0]
        out = []
        for e in evs:
            args: dict[str, list[str]] = {}
            for role, s, t in e["args"]:
                args.setdefault(role, []).append(" ".join(tokens[s:t]))
            out.append(
                {
                    "type": e["type"],
                    "trigger": " ".join(tokens[e["trigger"][0] : e["trigger"][1]]),
                    "arguments": {r: (v[0] if len(v) == 1 else v) for r, v in args.items()},
                }
            )
        return {"sentence": sentence, "events": out}

    def extract(self, text: str) -> list[dict[str, Any]]:
        """Teks bebas (satu atau banyak kalimat) -> daftar hasil per kalimat."""
        return [self.extract_sentence(s) for s in split_sentences(text)]

    # ---- persistensi ----
    def save(self, directory: str | Path) -> dict[str, Any]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.trigger_tagger.save(d / "trigger")
        self.arg_tagger.save(d / "argument")
        payload = {
            "kind": self.kind,
            "use_marker": self.use_marker,
            "trigger_labels": self.trigger_labels,
            "arg_labels": self.arg_labels,
            "spelling_map": self.spelling_map,
            "run_info": self.run_info,
        }
        manifest = write_manifest(d, payload)
        log.info("artefak model disimpan di %s", d)
        return manifest

    @classmethod
    def load(cls, directory: str | Path) -> EventExtractor:
        d = Path(directory)
        manifest = read_and_verify_manifest(d)
        if manifest["kind"] == "crf":
            from panji_event.models.crf import CRFTagger

            trig, arg = CRFTagger.load(d / "trigger"), CRFTagger.load(d / "argument")
        elif manifest["kind"] == "transformer":
            from panji_event.models.transformer import TransformerTagger

            trig, arg = TransformerTagger.load(d / "trigger"), TransformerTagger.load(d / "argument")
        else:
            raise ValueError(f"kind artefak tidak dikenal: {manifest['kind']}")
        return cls(
            trig,
            arg,
            manifest["use_marker"],
            manifest["trigger_labels"],
            manifest["arg_labels"],
            manifest.get("spelling_map", {}),
            manifest.get("run_info", {}),
        )
