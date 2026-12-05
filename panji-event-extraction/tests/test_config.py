from pathlib import Path

import pytest

from panji_event.config import Config, ConfigError

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["default.yaml", "smoke.yaml"])
def test_konfigurasi_bawaan_valid(name):
    cfg = Config.from_yaml(ROOT / "configs" / name)
    assert cfg.experiments and abs(sum(cfg.data.split) - 1) < 1e-9


@pytest.mark.parametrize(
    "raw",
    [
        {"bogus": 1},
        {"data": {"split": [0.5, 0.5, 0.5]}},
        {"data": {"tidak_ada": 1}},
        {"train": {"epochs": 0}},
        {"train": {"lr": -1}},
        {"experiments": [{"name": "a", "kind": "svm"}]},
        {"experiments": [{"name": "a", "kind": "transformer"}]},
        {"experiments": [{"name": "a", "kind": "crf"}, {"name": "a", "kind": "crf"}]},
        {"experiments": [{"kind": "crf"}]},
    ],
)
def test_konfigurasi_tidak_valid_ditolak(raw):
    with pytest.raises(ConfigError):
        Config.from_dict(raw)
