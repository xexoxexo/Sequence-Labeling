"""Konfigurasi eksperimen (YAML) dengan validasi ketat."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_KINDS = ("crf", "transformer")

DEFAULT_GAZETTEER: dict[str, list[str]] = {
    "GELAR": ["raden", "prabu", "dewi", "patih", "panji", "sang", "ki"],
    "LOKASI": ["jenggala", "kediri", "daha", "ngurawan", "gegelang"],
}


class ConfigError(ValueError):
    """Konfigurasi tidak valid."""


@dataclass
class DataConfig:
    path: str = "data/panji_event_annotations.jsonl"
    split: tuple[float, float, float] = (0.70, 0.15, 0.15)
    max_warning_rate: float = 0.01  # batas rasio anotasi yang gagal dicocokkan ke teks
    normalize: bool = False
    spelling_map_path: str | None = None


@dataclass
class TrainConfig:
    seed: int = 42
    max_len: int = 128
    batch_size: int = 16
    epochs: int = 15
    patience: int = 4
    lr: float = 3e-5
    head_lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1


@dataclass
class ExperimentSpec:
    name: str
    kind: str
    model: str | None = None
    use_crf: bool = False
    use_marker: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    experiments: list[ExperimentSpec] = field(default_factory=list)
    gazetteer: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_GAZETTEER.items()}
    )

    # ---- konstruksi ----
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        unknown = set(raw) - {"data", "train", "experiments", "gazetteer"}
        if unknown:
            raise ConfigError(f"Kunci konfigurasi tidak dikenal: {sorted(unknown)}")
        cfg = cls(
            data=_build(DataConfig, raw.get("data", {}), "data"),
            train=_build(TrainConfig, raw.get("train", {}), "train"),
            experiments=[
                _build(ExperimentSpec, e, f"experiments[{i}]")
                for i, e in enumerate(raw.get("experiments", []))
            ],
            gazetteer={
                k: [str(w).lower() for w in v] for k, v in raw.get("gazetteer", DEFAULT_GAZETTEER).items()
            },
        )
        cfg.data.split = tuple(float(x) for x in cfg.data.split)  # type: ignore[assignment]
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: isi YAML harus berupa mapping")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    # ---- validasi ----
    def validate(self) -> None:
        d, t = self.data, self.train
        if len(d.split) != 3 or any(x <= 0 for x in d.split) or abs(sum(d.split) - 1.0) > 1e-6:
            raise ConfigError("data.split harus tiga angka positif yang berjumlah 1.0")
        if not 0 <= d.max_warning_rate <= 1:
            raise ConfigError("data.max_warning_rate harus di antara 0 dan 1")
        for name in ("max_len", "batch_size", "epochs", "patience"):
            if getattr(t, name) < 1:
                raise ConfigError(f"train.{name} harus >= 1")
        for name in ("lr", "head_lr"):
            if getattr(t, name) <= 0:
                raise ConfigError(f"train.{name} harus > 0")
        names = [e.name for e in self.experiments]
        if len(set(names)) != len(names):
            raise ConfigError("Nama eksperimen harus unik")
        for e in self.experiments:
            if e.kind not in VALID_KINDS:
                raise ConfigError(f"experiments '{e.name}': kind harus salah satu dari {VALID_KINDS}")
            if e.kind == "transformer" and not e.model:
                raise ConfigError(f"experiments '{e.name}': kind=transformer wajib mengisi 'model'")


def _build(cls: type, raw: Any, where: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: harus berupa mapping")
    allowed = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{where}: kunci tidak dikenal {sorted(unknown)}; yang valid: {sorted(allowed)}")
    try:
        return cls(**raw)
    except TypeError as exc:  # field wajib hilang
        raise ConfigError(f"{where}: {exc}") from exc


def load_spelling_map(path: str | None) -> dict[str, str]:
    """Peta normalisasi ejaan (JSON: {"tjari": "cari"}); kosong bila path tidak diberikan."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(k).lower(): str(v) for k, v in data.items()}
