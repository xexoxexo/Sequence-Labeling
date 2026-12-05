"""CLI inferensi: `panji-predict --model-dir DIR --text "..."`."""

from __future__ import annotations

import argparse
import json
import sys

from panji_event.pipeline import EventExtractor
from panji_event.utils import configure_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ekstraksi event dari teks Panji memakai model terlatih.")
    ap.add_argument("--model-dir", required=True, help="Direktori artefak (berisi manifest.json)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="Teks yang diekstraksi")
    src.add_argument("--input", help="Berkas teks UTF-8 (satu dokumen); '-' untuk stdin")
    ap.add_argument("--log-level", default="WARNING")
    args = ap.parse_args(argv)
    configure_logging(args.log_level)

    if args.text is not None:
        text = args.text
    elif args.input == "-":
        text = sys.stdin.read()
    else:
        with open(args.input, encoding="utf-8") as fh:
            text = fh.read()

    extractor = EventExtractor.load(args.model_dir)
    print(json.dumps({"sentences": extractor.extract(text)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
