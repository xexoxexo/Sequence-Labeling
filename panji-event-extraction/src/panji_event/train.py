"""CLI pelatihan dan evaluasi: `panji-train --config configs/default.yaml`.

Alur: muat & validasi data -> konversi BIO -> split per cerita -> jalankan eksperimen ->
tabel hasil, error analysis, dan artefak model terbaik (dipilih dengan F1 event pada DEV, bukan test).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from panji_event.config import Config, ConfigError, ExperimentSpec, load_spelling_map
from panji_event.data import (
    DataFormatError,
    build_task_data,
    convert_corpus,
    count_annotations,
    group_split,
    label_list,
    load_jsonl,
)
from panji_event.errors import analyze_errors
from panji_event.metrics import collapse, evaluate_end_to_end, sl_scores
from panji_event.pipeline import EventExtractor, Tagger, predict_events
from panji_event.utils import configure_logging, environment_info, set_seed, sha256_file

log = logging.getLogger("panji_event.train")

BEST_METRIC = "DEV E2E Event F1"


def build_tagger(spec: ExperimentSpec, labels: Sequence[str], cfg: Config) -> Tagger:
    if spec.kind == "crf":
        from panji_event.models.crf import CRFTagger

        return CRFTagger(gazetteer=cfg.gazetteer)
    try:
        from panji_event.models.transformer import TransformerTagger
    except ImportError as exc:  # pragma: no cover - bergantung lingkungan
        raise SystemExit('Eksperimen transformer butuh extras: pip install -e ".[transformer]"') from exc
    return TransformerTagger(labels, model_name=spec.model, use_crf=spec.use_crf, params=cfg.train)


def run_experiment(
    spec: ExperimentSpec,
    splits: tuple[list, list, list],
    cfg: Config,
    trig_labels: list[str],
    arg_labels: list[str],
    spelling_map: dict[str, str],
) -> tuple[dict[str, Any], EventExtractor, list[list[dict[str, Any]]]]:
    set_seed(cfg.train.seed)
    train, dev, test = splits
    um = spec.use_marker
    t_tr, a_tr = build_task_data(train, um)
    t_dv, a_dv = build_task_data(dev, um)
    t_te, a_te = build_task_data(test, um)

    log.info("[%s] melatih tagger trigger (%d kalimat)", spec.name, len(t_tr))
    trig = build_tagger(spec, trig_labels, cfg).fit(t_tr, t_dv)
    log.info("[%s] melatih tagger argumen (%d instans)", spec.name, len(a_tr))
    arg = build_tagger(spec, arg_labels, cfg).fit(a_tr, a_dv)

    tg, tp = [i["labels"] for i in t_te], trig.predict(t_te)  # tahap 1 saja
    ag, ap = [i["labels"] for i in a_te], arg.predict(a_te)  # tahap 2 dengan trigger gold
    test_events = predict_events(trig, arg, test, um)
    dev_events = predict_events(trig, arg, dev, um)
    e2e = evaluate_end_to_end(test, test_events)
    e2e_dev = evaluate_end_to_end(dev, dev_events)
    row = {
        "Model": spec.name,
        "Trigger ID F1": sl_scores(collapse(tg), collapse(tp))["F1"],
        "Trigger Cls F1": sl_scores(tg, tp)["F1"],
        "Arg ID F1": sl_scores(collapse(ag), collapse(ap))["F1"],
        "Arg Role F1": sl_scores(ag, ap)["F1"],
        "E2E Trigger F1": e2e["trig_cls"]["F1"],
        "E2E Arg→Trigger F1": e2e["arg"]["F1"],
        "E2E Event P": e2e["event"]["P"],
        "E2E Event R": e2e["event"]["R"],
        "E2E Event F1": e2e["event"]["F1"],
        BEST_METRIC: e2e_dev["event"]["F1"],
    }
    extractor = EventExtractor(trig, arg, um, trig_labels, arg_labels, spelling_map)
    return row, extractor, test_events


def prepare_data(cfg: Config, data_path: str | None, use_dummy: bool, allow_warnings: bool):
    spelling_map = load_spelling_map(cfg.data.spelling_map_path) if cfg.data.normalize else {}
    if use_dummy:
        from panji_event.dummy import make_dummy_corpus

        log.warning("MEMAKAI DATA DUMMY: skor tidak bermakna secara ilmiah.")
        rows, path, data_sha = make_dummy_corpus(), None, None
    else:
        path = data_path or cfg.data.path
        if not Path(path).is_file():
            raise SystemExit(f"Berkas data tidak ditemukan: {path} (gunakan --dummy untuk uji pipeline)")
        rows, data_sha = load_jsonl(path), sha256_file(path)
    examples = convert_corpus(rows, spelling_map)
    n_warn = sum(len(e["warnings"]) for e in examples)
    rate = n_warn / max(1, count_annotations(rows))
    log.info(
        "%d kalimat, %d event, %d warning konversi (rasio %.3f)",
        len(examples),
        sum(len(e["events"]) for e in examples),
        n_warn,
        rate,
    )
    if rate > cfg.data.max_warning_rate and not allow_warnings:
        for w in [w for e in examples for w in e["warnings"]][:10]:
            log.error("  %s", w)
        raise SystemExit(
            f"Rasio warning konversi {rate:.3f} melebihi batas {cfg.data.max_warning_rate}; "
            "perbaiki anotasi atau pakai --allow-warnings."
        )
    return examples, spelling_map, {"path": path, "sha256": data_sha, "n_rows": len(rows), "dummy": use_dummy}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Latih dan evaluasi model event extraction Panji.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", help="Override data.path pada konfigurasi")
    ap.add_argument("--output-dir", help="Default: runs/<timestamp>")
    ap.add_argument("--only", nargs="*", help="Jalankan hanya eksperimen dengan nama ini")
    ap.add_argument("--dummy", action="store_true", help="Pakai data dummy bawaan (hanya uji pipeline)")
    ap.add_argument("--allow-warnings", action="store_true", help="Abaikan batas rasio warning konversi")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    configure_logging(args.log_level)

    try:
        cfg = Config.from_yaml(args.config)
    except (ConfigError, OSError) as exc:
        raise SystemExit(f"Konfigurasi bermasalah: {exc}") from exc
    specs = [e for e in cfg.experiments if not args.only or e.name in args.only]
    if not specs:
        raise SystemExit("Tidak ada eksperimen yang dipilih.")

    try:
        examples, spelling_map, data_info = prepare_data(cfg, args.data, args.dummy, args.allow_warnings)
    except DataFormatError as exc:
        raise SystemExit(f"Data bermasalah: {exc}") from exc

    train, dev, test = group_split(examples, cfg.data.split, cfg.train.seed)
    log.info("split: train=%d dev=%d test=%d", len(train), len(dev), len(test))
    trig_labels = label_list(build_task_data(examples, True)[0])
    arg_labels = label_list(build_task_data(examples, True)[1])

    out = Path(args.output_dir or f"runs/{datetime.now(timezone.utc):%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    best_ex: EventExtractor | None = None
    best_events: list[list[dict[str, Any]]] = []
    best_score = -1.0
    for spec in specs:
        log.info("=== %s ===", spec.name)
        row, extractor, test_events = run_experiment(
            spec, (train, dev, test), cfg, trig_labels, arg_labels, spelling_map
        )
        rows.append(row)
        if row[BEST_METRIC] > best_score:  # simpan hanya yang terbaik di memori (model besar)
            best_score, best_ex, best_events = row[BEST_METRIC], extractor, test_events

    assert best_ex is not None
    results = pd.DataFrame(rows).set_index("Model")
    results.round(4).to_csv(out / "results.csv")
    best = str(results[BEST_METRIC].idxmax())
    log.info("model terbaik (dipilih dari %s): %s", BEST_METRIC, best)
    print(results.round(3).to_string())

    err = analyze_errors(test, best_events)
    err.to_csv(out / "error_analysis_best.csv", index=False)

    run_info = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_experiment": best,
        "selection_metric": BEST_METRIC,
        "config": cfg.to_dict(),
        "data": data_info,
        "environment": environment_info(),
        "split_sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
        "metrics_best_test": results.loc[best].round(4).to_dict(),
    }
    best_ex.run_info = run_info
    best_ex.save(out / "best_model")
    (out / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    log.info("selesai; keluaran di %s", out)
    if data_info["dummy"]:
        print("\n⚠️  DATA DUMMY: skor di atas hanya membuktikan pipeline berjalan, bukan performa model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
