# -*- coding: utf-8 -*-
"""
Seeder & Converter Dataset Cerita Panji (2.000 kalimat kaya multi-event) ke MongoDB:
Database   : panji_event_db
Collection : annotated_events

Fitur:
1. Jika `panji_event_annotations.jsonl` belum mencapai 2.000 kalimat, otomatis memanggil
   `generate_dataset_2000.build_dataset(2000)` agar dataset lokal & file MongoDB ter-upgrade ke 2.000 kalimat.
2. Mengonversi `panji_event_annotations.jsonl` menjadi dokumen siap impor MongoDB:
   - `mongodb/annotated_events.json` (JSON Array -> cocok untuk MongoDB Compass & `mongoimport --jsonArray`)
   - `mongodb/annotated_events_mongoimport.jsonl` (NDJSON -> cocok untuk `mongoimport`)
3. (Opsional / saat dijalankan dengan `--seed`) Langsung mengunggah 2.000 dokumen ke
   MongoDB (`panji_event_db.annotated_events`) menggunakan pymongo + membuat index.

Cara pakai:
  # 1. Ekspor file JSON siap impor MongoDB saja (tanpa perlu server MongoDB hidup):
  python seed_mongodb.py --export-only

  # 2. Seed langsung ke MongoDB Atlas / lokal:
  python seed_mongodb.py --uri "mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/" --seed
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_JSONL = BASE_DIR / "panji_event_annotations.jsonl"
DEFAULT_MONGO_DIR = BASE_DIR / "mongodb"
DB_NAME = "panji_event_db"
COLLECTION_NAME = "annotated_events"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON tidak valid pada baris {line_no}: {exc}") from exc
    return rows


def build_mongodb_documents(raw_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Mengubah tiap baris JSONL menjadi dokumen MongoDB terstruktur untuk
    `panji_event_db.annotated_events`, dengan field `primary_event_type`
    (berdasarkan tipe event terlangka pada kalimat tersebut agar stratified split optimal).
    """
    # Hitung frekuensi global event_type untuk memilih primary_event_type yang paling informatif
    global_counts = collections.Counter(
        ev["event_type"] for row in raw_rows for ev in row.get("events", [])
    )

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    docs: List[Dict[str, Any]] = []

    for idx, row in enumerate(raw_rows, start=1):
        sentence_id = f"panji_{idx:04d}"
        doc_id = row.get("doc_id") or f"cerita_{idx:04d}"
        lakon = doc_id.rsplit("_", 1)[0] if "_" in doc_id else doc_id
        events = row.get("events", [])
        event_types = [ev["event_type"] for ev in events]

        if not event_types:
            primary_event_type = "NO_EVENT"
        else:
            # Pilih event_type dengan frekuensi global paling kecil agar kelas langka
            # tetap terwakili merata saat stratified split 70/15/15
            primary_event_type = min(event_types, key=lambda et: (global_counts[et], et))

        docs.append(
            {
                "_id": sentence_id,
                "sentence_id": sentence_id,
                "doc_id": doc_id,
                "lakon": lakon,
                "text": row["text"],
                "events": events,
                "event_types": sorted(set(event_types)),
                "primary_event_type": primary_event_type,
                "num_events": len(events),
                "is_multi_event": len(events) > 1,
                "schema_version": "1.0",
                "created_at": now_iso,
            }
        )

    return docs


def export_mongo_files(docs: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_array_path = out_dir / "annotated_events.json"
    ndjson_path = out_dir / "annotated_events_mongoimport.jsonl"

    with json_array_path.open("w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    with ndjson_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"[OK] Ekspor MongoDB JSON Array : {json_array_path} ({len(docs)} dokumen)")
    print(f"[OK] Ekspor MongoDB NDJSON     : {ndjson_path} ({len(docs)} dokumen)")


def seed_to_mongodb(
    docs: List[Dict[str, Any]],
    mongo_uri: str,
    db_name: str = DB_NAME,
    collection_name: str = COLLECTION_NAME,
    drop_existing: bool = True,
) -> None:
    try:
        from pymongo import ASCENDING, MongoClient
    except ImportError as exc:
        raise ImportError(
            "Library `pymongo` belum terpasang. Jalankan: pip install pymongo"
        ) from exc

    client = MongoClient(mongo_uri)
    db = client[db_name]
    col = db[collection_name]

    if drop_existing:
        col.delete_many({})

    if docs:
        for i in range(0, len(docs), 500):
            col.insert_many(docs[i : i + 500], ordered=True)

    col.create_index([("sentence_id", ASCENDING)], unique=True)
    col.create_index([("doc_id", ASCENDING)])
    col.create_index([("primary_event_type", ASCENDING)])
    col.create_index([("event_types", ASCENDING)])

    count = col.count_documents({})
    print(f"[OK] Berhasil mengunggah {count} dokumen ke MongoDB: {db_name}.{collection_name}")
    client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Konversi & seed 2.000 dataset Cerita Panji ke MongoDB (panji_event_db.annotated_events)."
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=2000,
        help="Jumlah kalimat target minimal (default: 2000)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_JSONL,
        help="Path file JSONL anotasi (default: panji_event_annotations.jsonl)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_MONGO_DIR,
        help="Folder output file siap impor MongoDB (default: mongodb/)",
    )
    parser.add_argument(
        "--uri",
        type=str,
        default=os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
        help="MongoDB connection URI (Atlas atau lokal)",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Unggah langsung ke server MongoDB menggunakan --uri",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Hanya ekspor file JSON/NDJSON siap impor MongoDB tanpa koneksi ke server",
    )
    args = parser.parse_args()

    raw_rows = load_jsonl(args.input) if args.input.exists() else []
    if len(raw_rows) < args.target_size:
        print(f"[INFO] `{args.input.name}` berisi {len(raw_rows)} baris (< {args.target_size}). Meng-generate {args.target_size} kalimat...")
        from generate_dataset_2000 import build_dataset

        raw_rows = build_dataset(target_total=args.target_size, seed=2026)
        with args.input.open("w", encoding="utf-8") as f:
            for r in raw_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[OK] `{args.input}` diperbarui menjadi {len(raw_rows)} kalimat.")

    docs = build_mongodb_documents(raw_rows)
    export_mongo_files(docs, args.out_dir)

    dist = collections.Counter(d["primary_event_type"] for d in docs)
    print("\nDistribusi primary_event_type untuk stratified split:")
    for k, v in sorted(dist.items()):
        print(f"  - {k:20s}: {v}")

    if args.seed and not args.export_only:
        seed_to_mongodb(docs, mongo_uri=args.uri)


if __name__ == "__main__":
    main()
