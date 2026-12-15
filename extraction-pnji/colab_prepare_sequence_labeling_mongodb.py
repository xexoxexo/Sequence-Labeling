# -*- coding: utf-8 -*-
"""
Skrip Google Colab — Persiapan Dataset Sequence Labeling Cerita Panji dari MongoDB (Judul 4)
=============================================================================================
Alur end-to-end sesuai spesifikasi teknis:
1. Mengambil 2.000 data beranotasi dari MongoDB: `panji_event_db.annotated_events`
   (tersedia helper auto-seed dari `panji_event_annotations.jsonl` / `mongodb/annotated_events.json`
   jika koleksi masih kosong).
2. Membagi 2.000 data menjadi 70% Train (1.400), 15% Validation (300), dan 15% Test (300)
   secara STRATIFIED berdasarkan distribusi `event_type`.
3. Membentuk DUA format dataset Sequence Labeling dengan skema BIO (`B-`, `I-`, `O`):
   - Task 1 (Trigger Detection): tokenisasi kata -> `B-<EVENT_TYPE>`, `I-<EVENT_TYPE>`, `O`.
   - Task 2 (Trigger-Conditioned Argument Extraction): per event menyisipkan marker
     `[TRG]` sebelum trigger dan `[/TRG]` sesudah trigger, lalu melabeli argumen milik
     trigger tersebut dengan `B-<ROLE>`, `I-<ROLE>`, `O`.
4. Melakukan Subword Alignment menggunakan tokenizer Hugging Face `indolem/indobert-base-uncased`
   (Catatan: repo resmi Hugging Face adalah `indolem/indobert-base-uncased`, bukan `indobolem/...`):
   - Special tokens (`[CLS]`, `[SEP]`, `[PAD]`) diberi label `-100`.
   - Subtoken pertama tiap kata menerima label asli (`B-`, `I-`, atau `O`).
   - Subtoken lanjutan (`##...`) diberi label `-100` (default `subtoken_strategy="ignore"`),
     atau opsi `subtoken_strategy="propagate_i"` untuk `I-` yang konsisten.
5. Menyimpan hasil split + representasi BIO & subword alignment kembali ke MongoDB
   (`panji_event_db.dataset_splits`) dan mengekspor cadangan `.jsonl` ke Google Drive.

Instalasi paket di Google Colab (jalankan di sel pertama Colab):
    !pip install -q pymongo transformers scikit-learn pandas

Contoh menjalankan di Google Colab:
    import os
    os.environ["MONGO_URI"] = "mongodb+srv://<user>:<password>@<cluster>.mongodb.net/"
    !python colab_prepare_sequence_labeling_mongodb.py
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ============================================================================
# KONFIGURASI UTAMA
# ============================================================================

CONFIG: Dict[str, Any] = {
    # Pilih mode sumber data:
    #   True  -> pakai MongoDB (`panji_event_db.annotated_events` -> `panji_event_db.dataset_splits`) + backup .jsonl
    #   False -> TANPA MongoDB (langsung baca `panji_event_annotations.jsonl` & simpan split .jsonl ke Drive/lokal)
    "use_mongodb": True,
    # Koneksi MongoDB (prioritas: Colab Secrets -> env var MONGO_URI -> localhost)
    "mongo_uri": os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
    "db_name": "panji_event_db",
    "source_collection": "annotated_events",
    "target_collection": "dataset_splits",
    # Auto-seed / auto-upgrade jika koleksi `annotated_events` kosong atau < target_corpus_size (2.000)
    "target_corpus_size": 2000,
    "auto_seed_if_empty": True,
    "seed_source_path": "panji_event_annotations.jsonl",
    # Split Stratified 70% / 15% / 15%
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "seed": 42,
    # Tokenizer Hugging Face resmi IndoLEM IndoBERT
    # (koreksi dari typo `indobolem/indobert-base-uncased` -> `indolem/indobert-base-uncased`)
    "tokenizer_name": "indolem/indobert-base-uncased",
    "max_length": 128,
    "pad_to_max_length": True,
    # "ignore" -> subtoken lanjutan (##...) diberi -100 (disarankan untuk evaluasi span seqeval)
    # "propagate_i" -> subtoken lanjutan menerima I-<TAG> yang konsisten
    "subtoken_strategy": "ignore",
    # Marker khusus untuk Task 2
    "trg_open": "[TRG]",
    "trg_close": "[/TRG]",
    # Direktori ekspor cadangan Google Drive (fallback lokal bila di luar Colab)
    "drive_export_dir": "/content/drive/MyDrive/Panji_Sequence_Labeling/dataset_splits",
    "local_fallback_export_dir": "exports_dataset_splits",
    "replace_existing_splits": True,
}

# Regex tokenisasi tingkat kata (konsisten dengan pipeline Panji Sequence Labeling)
TOKEN_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*|[^\w\s]", re.UNICODE)


# ============================================================================
# UTILITAS COLAB & GOOGLE DRIVE
# ============================================================================

def is_running_in_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_mongo_uri(default_uri: str) -> str:
    """Ambil MONGO_URI dari Colab Secrets (jika tersedia), env var, atau default."""
    if os.environ.get("MONGO_URI"):
        return os.environ["MONGO_URI"]
    if is_running_in_colab():
        try:
            from google.colab import userdata  # type: ignore
            secret_uri = userdata.get("MONGO_URI")
            if secret_uri:
                return secret_uri
        except Exception:
            pass
    return default_uri


def resolve_export_dir(cfg: Dict[str, Any]) -> Path:
    """Mount Google Drive jika berjalan di Google Colab; jika tidak, pakai folder lokal."""
    if is_running_in_colab():
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive", force_remount=False)
        out_dir = Path(cfg["drive_export_dir"])
    else:
        out_dir = Path(__file__).resolve().parent / cfg["local_fallback_export_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# ============================================================================
# 1. KONEKSI & PENGAMBILAN DATA DARI MONGODB (`panji_event_db.annotated_events`)
# ============================================================================

def load_annotated_events_from_mongodb(
    mongo_uri: str,
    db_name: str = "panji_event_db",
    collection_name: str = "annotated_events",
    auto_seed_if_empty: bool = True,
    seed_source_path: str = "panji_event_annotations.jsonl",
    target_corpus_size: int = 2000,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """
    Menghubungkan ke MongoDB dan mengambil seluruh dokumen beranotasi dari
    `panji_event_db.annotated_events`. Jika jumlah dokumen masih < `target_corpus_size`
    (mis. masih kosong atau masih versi lama 1.000 dokumen), otomatis meng-upgrade koleksi
    menjadi 2.000 dokumen kaya multi-event.
    """
    from pymongo import ASCENDING, MongoClient

    client = MongoClient(mongo_uri)
    db = client[db_name]
    col = db[collection_name]

    count = col.count_documents({})
    if count < target_corpus_size and auto_seed_if_empty:
        seed_path = Path(seed_source_path)
        if not seed_path.exists():
            seed_path = Path(__file__).resolve().parent / seed_source_path

        from seed_mongodb import build_mongodb_documents, load_jsonl

        raw_rows = load_jsonl(seed_path) if seed_path.exists() else []
        if len(raw_rows) < target_corpus_size:
            print(
                f"[INFO] Meng-generate {target_corpus_size} kalimat Cerita Panji kaya multi-event..."
            )
            from generate_dataset_2000 import build_dataset

            raw_rows = build_dataset(target_total=target_corpus_size, seed=2026)
            with seed_path.open("w", encoding="utf-8") as f:
                for r in raw_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(
            f"[INFO] Koleksi {db_name}.{collection_name} berisi {count} dokumen (< {target_corpus_size}). "
            f"Memperbarui koleksi menjadi {len(raw_rows)} dokumen..."
        )
        docs = build_mongodb_documents(raw_rows)
        col.delete_many({})
        for i in range(0, len(docs), 500):
            col.insert_many(docs[i : i + 500], ordered=True)
        col.create_index([("sentence_id", ASCENDING)], unique=True)
        col.create_index([("primary_event_type", ASCENDING)])
        count = col.count_documents({})
        print(f"[OK] Auto-seed/upgrade selesai: {count} dokumen masuk ke {db_name}.{collection_name}")

    docs = list(col.find({}).sort("sentence_id", ASCENDING))
    if not docs:
        raise RuntimeError(
            f"Koleksi `{db_name}.{collection_name}` kosong! "
            f"Jalankan `seed_mongodb.py --seed` atau impor `mongodb/annotated_events.json` terlebih dahulu."
        )

    print(f"[OK] Memuat {len(docs)} dokumen dari MongoDB `{db_name}.{collection_name}`.")
    return client, docs


# ============================================================================
# 2. STRATIFIED SPLIT 70% TRAIN (700) / 15% VAL (150) / 15% TEST (150)
# ============================================================================

def compute_stratify_labels(docs: Sequence[Dict[str, Any]]) -> List[str]:
    """
    Menentukan label stratifikasi per kalimat berdasarkan distribusi `event_type`.
    - Kalimat tanpa event -> "NO_EVENT"
    - Kalimat dengan 1+ event -> `event_type` terlangka secara global pada kalimat tsb
      agar event minoritas (mis. MARRIAGE_RELATION) terbagi seimbang di Train/Val/Test.
    """
    global_et_counts = collections.Counter(
        ev["event_type"] for doc in docs for ev in doc.get("events", [])
    )
    labels: List[str] = []
    for doc in docs:
        ets = [ev["event_type"] for ev in doc.get("events", [])]
        if not ets:
            labels.append("NO_EVENT")
        else:
            rarest = min(ets, key=lambda et: (global_et_counts[et], et))
            labels.append(rarest)
    return labels


def stratified_split_70_15_15(
    docs: Sequence[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Membagi dataset menjadi 70% Train (700), 15% Validation (150), dan 15% Test (150)
    secara stratified berdasarkan distribusi `event_type`.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Jumlah rasio train + val + test harus = 1.0")

    n = len(docs)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)
    n_test = n - n_train - n_val

    strat_labels = compute_stratify_labels(docs)
    indices = list(range(n))

    try:
        from sklearn.model_selection import train_test_split

        train_idx, temp_idx, _, temp_labels = train_test_split(
            indices,
            strat_labels,
            train_size=n_train,
            stratify=strat_labels,
            random_state=seed,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            train_size=n_val,
            test_size=n_test,
            stratify=temp_labels,
            random_state=seed,
        )
    except Exception:
        # Fallback stratified deterministik murni Python (bila sklearn tidak tersedia)
        rng = random.Random(seed)
        buckets: Dict[str, List[int]] = collections.defaultdict(list)
        for idx, lab in zip(indices, strat_labels):
            buckets[lab].append(idx)

        train_idx, val_idx, test_idx = [], [], []
        remainders: List[Tuple[float, float, int]] = []

        for lab in sorted(buckets.keys()):
            grp = buckets[lab]
            rng.shuffle(grp)
            k = len(grp)
            t_exact = k * train_ratio
            v_exact = k * val_ratio
            t_k = int(t_exact)
            v_k = int(v_exact)
            te_k = int(k * test_ratio)
            train_idx.extend(grp[:t_k])
            val_idx.extend(grp[t_k : t_k + v_k])
            test_idx.extend(grp[t_k + v_k : t_k + v_k + te_k])
            leftover = grp[t_k + v_k + te_k :]
            for item in leftover:
                remainders.append((t_exact - t_k, v_exact - v_k, item))

        rng.shuffle(remainders)
        for _, _, item in remainders:
            if len(train_idx) < n_train:
                train_idx.append(item)
            elif len(val_idx) < n_val:
                val_idx.append(item)
            else:
                test_idx.append(item)

    splits = {
        "train": [docs[i] for i in sorted(train_idx)],
        "validation": [docs[i] for i in sorted(val_idx)],
        "test": [docs[i] for i in sorted(test_idx)],
    }

    assert len(splits["train"]) == n_train, f"Train size mismatch: {len(splits['train'])} != {n_train}"
    assert len(splits["validation"]) == n_val, f"Val size mismatch: {len(splits['validation'])} != {n_val}"
    assert len(splits["test"]) == n_test, f"Test size mismatch: {len(splits['test'])} != {n_test}"
    return splits


# ============================================================================
# 3. KONVERSI KE DUA FORMAT BIO SEQUENCE LABELING (TASK 1 & TASK 2)
# ============================================================================

def word_tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def find_phrase_starts(tokens: Sequence[str], phrase_tokens: Sequence[str]) -> List[int]:
    m = len(phrase_tokens)
    if m == 0:
        return []
    low_toks = [t.lower() for t in tokens]
    low_ph = [t.lower() for t in phrase_tokens]
    return [i for i in range(len(tokens) - m + 1) if low_toks[i : i + m] == low_ph]


def spans_to_bio_tags(n_tokens: int, spans: Sequence[Tuple[str, int, int]]) -> Tuple[List[str], int]:
    """Konversi daftar span (label, start, end) -> urutan tag BIO (`B-`, `I-`, `O`)."""
    tags = ["O"] * n_tokens
    conflicts = 0
    for lab, start, end in sorted(spans, key=lambda x: (x[1], -(x[2] - x[1]))):
        if any(t != "O" for t in tags[start:end]):
            conflicts += 1
            continue
        tags[start] = f"B-{lab}"
        for j in range(start + 1, end):
            tags[j] = f"I-{lab}"
    return tags, conflicts


def parse_document_spans(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Memetakan anotasi teks trigger & argumen pada dokumen menjadi indeks token [start, end)."""
    tokens = word_tokenize(doc["text"])
    warnings: List[str] = []
    parsed_events: List[Dict[str, Any]] = []
    used_trigger_starts = set()

    for ev_idx, ev in enumerate(doc.get("events", [])):
        trig_toks = word_tokenize(ev["trigger"])
        cands = [s for s in find_phrase_starts(tokens, trig_toks) if s not in used_trigger_starts]
        if not cands:
            warnings.append(f"[{doc.get('sentence_id')}] trigger '{ev['trigger']}' tidak ditemukan")
            continue
        ts = cands[0]
        te = ts + len(trig_toks)
        used_trigger_starts.add(ts)

        parsed_args: List[Tuple[str, int, int, str]] = []
        for arg in ev.get("arguments", []):
            arg_toks = word_tokenize(arg["text"])
            arg_cands = find_phrase_starts(tokens, arg_toks)
            if not arg_cands:
                warnings.append(f"[{doc.get('sentence_id')}] argumen '{arg['text']}' tidak ditemukan")
                continue
            s = min(arg_cands, key=lambda x: abs(x - ts))
            e = s + len(arg_toks)
            if s < te and e > ts:
                warnings.append(
                    f"[{doc.get('sentence_id')}] argumen '{arg['text']}' menimpa trigger '{ev['trigger']}'"
                )
                continue
            parsed_args.append((arg["role"], s, e, arg["text"]))

        parsed_events.append(
            {
                "event_index": ev_idx,
                "event_type": ev["event_type"],
                "trigger_text": ev["trigger"],
                "trigger_span": (ts, te),
                "arguments": parsed_args,
            }
        )

    return {
        "sentence_id": str(doc.get("sentence_id") or doc.get("_id")),
        "doc_id": doc.get("doc_id", "unknown"),
        "lakon": doc.get("lakon", "unknown"),
        "text": doc["text"],
        "tokens": tokens,
        "events": parsed_events,
        "warnings": warnings,
    }


def build_task1_trigger_record(parsed: Dict[str, Any], split_name: str) -> Tuple[Dict[str, Any], int]:
    """
    Task 1 — Trigger Detection:
    Tokenisasi tingkat kata dengan label BIO: `B-<EVENT_TYPE>`, `I-<EVENT_TYPE>`, dan `O`.
    """
    spans = [(ev["event_type"], ev["trigger_span"][0], ev["trigger_span"][1]) for ev in parsed["events"]]
    bio_labels, conflicts = spans_to_bio_tags(len(parsed["tokens"]), spans)
    record = {
        "record_type": "task1_trigger",
        "split": split_name,
        "sentence_id": parsed["sentence_id"],
        "doc_id": parsed["doc_id"],
        "lakon": parsed["lakon"],
        "text": parsed["text"],
        "tokens": parsed["tokens"],
        "bio_labels": bio_labels,
        "num_events": len(parsed["events"]),
        "triggers": [
            {
                "event_index": ev["event_index"],
                "event_type": ev["event_type"],
                "trigger_text": ev["trigger_text"],
                "token_span": list(ev["trigger_span"]),
            }
            for ev in parsed["events"]
        ],
    }
    return record, conflicts


def build_task2_argument_records(
    parsed: Dict[str, Any],
    split_name: str,
    trg_open: str = "[TRG]",
    trg_close: str = "[/TRG]",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Task 2 — Trigger-Conditioned Argument Extraction:
    Untuk setiap event dalam kalimat, menyisipkan `[TRG]` sebelum trigger dan `[/TRG]`
    sesudah trigger, lalu memberi label `B-<ROLE>` / `I-<ROLE>` hanya pada argumen yang
    terhubung ke trigger tersebut (`O` untuk token lain, termasuk marker & trigger).
    """
    records: List[Dict[str, Any]] = []
    total_conflicts = 0
    orig_tokens = parsed["tokens"]

    for ev in parsed["events"]:
        ts, te = ev["trigger_span"]

        # Sisipkan [TRG] sebelum trigger dan [/TRG] sesudah trigger
        marked_tokens = (
            orig_tokens[:ts] + [trg_open] + orig_tokens[ts:te] + [trg_close] + orig_tokens[te:]
        )
        orig_token_indices = (
            list(range(ts)) + [-1] + list(range(ts, te)) + [-1] + list(range(te, len(orig_tokens)))
        )

        # Pemetaan indeks token asli -> indeks pada urutan bertanda marker
        def map_pos(idx: int) -> int:
            return idx + (1 if idx >= ts else 0) + (1 if idx >= te else 0)

        marked_arg_spans = [
            (role, map_pos(a_start), map_pos(a_end - 1) + 1)
            for role, a_start, a_end, _ in ev["arguments"]
        ]
        bio_labels, conflicts = spans_to_bio_tags(len(marked_tokens), marked_arg_spans)
        total_conflicts += conflicts

        records.append(
            {
                "record_type": "task2_argument",
                "split": split_name,
                "sentence_id": parsed["sentence_id"],
                "doc_id": parsed["doc_id"],
                "lakon": parsed["lakon"],
                "event_index": ev["event_index"],
                "event_type": ev["event_type"],
                "trigger_text": ev["trigger_text"],
                "trigger_span_orig": [ts, te],
                "trigger_span_marked": [map_pos(ts), map_pos(te - 1) + 1],
                "text": parsed["text"],
                "marked_text": " ".join(marked_tokens),
                "tokens": marked_tokens,
                "orig_token_indices": orig_token_indices,
                "bio_labels": bio_labels,
            }
        )

    return records, total_conflicts


def build_label_vocab(records: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Membangun daftar label BIO deterministik: ['O', 'B-...', 'I-...']."""
    entity_types = sorted(
        {lab[2:] for rec in records for lab in rec["bio_labels"] if lab != "O"}
    )
    labels = ["O"] + [f"{prefix}-{etype}" for etype in entity_types for prefix in ("B", "I")]
    label2id = {lab: idx for idx, lab in enumerate(labels)}
    id2label = {idx: lab for idx, lab in enumerate(labels)}
    return labels, label2id, id2label


# ============================================================================
# 4. SUBWORD ALIGNMENT (`indolem/indobert-base-uncased`)
# ============================================================================

def load_indobert_tokenizer(
    tokenizer_name: str = "indolem/indobert-base-uncased",
    trg_open: str = "[TRG]",
    trg_close: str = "[/TRG]",
):
    """
    Memuat fast tokenizer `indolem/indobert-base-uncased` dan mendaftarkan
    `[TRG]` serta `[/TRG]` sebagai additional_special_tokens agar tidak terpecah
    menjadi subword.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    num_added = tokenizer.add_special_tokens(
        {"additional_special_tokens": [trg_open, trg_close]}
    )
    print(
        f"[OK] Tokenizer `{tokenizer_name}` dimuat "
        f"(vocab_size={len(tokenizer)}, added_special_tokens={num_added}: {[trg_open, trg_close]})"
    )
    return tokenizer


def align_subword_labels(
    tokens: Sequence[str],
    bio_labels: Sequence[str],
    tokenizer: Any,
    label2id: Dict[str, int],
    max_length: int = 128,
    pad_to_max_length: bool = True,
    subtoken_strategy: str = "ignore",
) -> Dict[str, Any]:
    """
    Menyelaraskan label BIO tingkat kata ke tingkat subword untuk tokenizer BERT/IndoBERT.

    Aturan alignment:
    1. Special tokens (`[CLS]`, `[SEP]`, `[PAD]`) -> `word_id is None` -> label `-100`.
    2. Subtoken pertama dari setiap kata -> menerima ID label asli (`B-`, `I-`, atau `O`).
    3. Subtoken lanjutan (`##...`):
       - `subtoken_strategy == "ignore"` (default, direkomendasikan): diberi `-100`
         agar loss & evaluasi span (seqeval) tidak terdistorsi jumlah pecahan subword.
       - `subtoken_strategy == "propagate_i"`: diberi label `I-<TAG>` yang konsisten
         (`B-X` -> `I-X`, `I-X` -> `I-X`, `O` -> `O`).
    """
    if subtoken_strategy not in ("ignore", "propagate_i"):
        raise ValueError("subtoken_strategy harus 'ignore' atau 'propagate_i'")

    padding_arg: Any = "max_length" if pad_to_max_length else False
    encoding = tokenizer(
        list(tokens),
        is_split_into_words=True,
        truncation=True,
        padding=padding_arg,
        max_length=max_length,
    )
    word_ids = encoding.word_ids()
    subtokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])

    aligned_labels: List[int] = []
    prev_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            # Special token: [CLS], [SEP], [PAD]
            aligned_labels.append(-100)
        elif word_id != prev_word_id:
            # Subtoken pertama dari kata
            aligned_labels.append(label2id[bio_labels[word_id]])
        else:
            # Subtoken lanjutan (##...)
            if subtoken_strategy == "ignore":
                aligned_labels.append(-100)
            else:
                orig_lab = bio_labels[word_id]
                if orig_lab.startswith("B-"):
                    aligned_labels.append(label2id["I-" + orig_lab[2:]])
                else:
                    aligned_labels.append(label2id[orig_lab])
        prev_word_id = word_id

    result = {
        "input_ids": [int(x) for x in encoding["input_ids"]],
        "attention_mask": [int(x) for x in encoding["attention_mask"]],
        "aligned_labels": aligned_labels,
        "subtokens": subtokens,
        "word_ids": [(-1 if w is None else int(w)) for w in word_ids],
    }
    if "token_type_ids" in encoding:
        result["token_type_ids"] = [int(x) for x in encoding["token_type_ids"]]
    return result


# ============================================================================
# 5. SIMPAN KE MONGODB (`panji_event_db.dataset_splits`) & EKSPOR GOOGLE DRIVE
# ============================================================================

def save_splits_to_mongodb(
    client: Any,
    db_name: str,
    collection_name: str,
    task1_records: List[Dict[str, Any]],
    task2_records: List[Dict[str, Any]],
    metadata_doc: Dict[str, Any],
    replace_existing: bool = True,
) -> int:
    from pymongo import ASCENDING

    col = client[db_name][collection_name]
    if replace_existing:
        col.delete_many({})

    docs_to_insert: List[Dict[str, Any]] = [metadata_doc] + task1_records + task2_records
    # Insert per batch 500 dokumen agar aman terhadap batas ukuran payload BSON
    batch_size = 500
    for i in range(0, len(docs_to_insert), batch_size):
        col.insert_many(docs_to_insert[i : i + batch_size], ordered=True)

    col.create_index([("record_type", ASCENDING), ("split", ASCENDING)])
    col.create_index([("sentence_id", ASCENDING)])
    col.create_index([("doc_id", ASCENDING)])

    total = col.count_documents({})
    print(
        f"[OK] Tersimpan {total} dokumen ke MongoDB `{db_name}.{collection_name}` "
        f"(1 metadata + {len(task1_records)} task1_trigger + {len(task2_records)} task2_argument)."
    )
    return total


def export_backups_to_drive(
    export_dir: Path,
    task1_records: List[Dict[str, Any]],
    task2_records: List[Dict[str, Any]],
    metadata_doc: Dict[str, Any],
) -> List[Path]:
    """Mengekspor cadangan split Task 1 & Task 2 dalam format `.jsonl` + metadata `.json`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    written_files: List[Path] = []

    for task_prefix, records in (
        ("task1_trigger", task1_records),
        ("task2_argument", task2_records),
    ):
        for split_name in ("train", "validation", "test"):
            subset = [r for r in records if r["split"] == split_name]
            out_path = export_dir / f"{task_prefix}_{split_name}.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for rec in subset:
                    clean_rec = {k: v for k, v in rec.items() if k != "_id"}
                    f.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
            written_files.append(out_path)
            print(f"[OK] Ekspor JSONL: {out_path} ({len(subset)} baris)")

    meta_path = export_dir / "label_mappings_and_metadata.json"
    clean_meta = {k: v for k, v in metadata_doc.items() if k != "_id"}
    meta_path.write_text(json.dumps(clean_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    written_files.append(meta_path)
    print(f"[OK] Ekspor Metadata: {meta_path}")
    return written_files


# ============================================================================
# ORCHESTRATOR UTAMA
# ============================================================================

def load_annotated_events_from_jsonl_only(
    seed_source_path: str = "panji_event_annotations.jsonl",
    target_corpus_size: int = 2000,
) -> List[Dict[str, Any]]:
    """Mode TANPA MongoDB: memuat langsung dari file `.jsonl` (auto-generate jika < target_corpus_size)."""
    seed_path = Path(seed_source_path)
    if not seed_path.exists():
        seed_path = Path(__file__).resolve().parent / seed_source_path

    from seed_mongodb import build_mongodb_documents, load_jsonl

    raw_rows = load_jsonl(seed_path) if seed_path.exists() else []
    if len(raw_rows) < target_corpus_size:
        print(f"[INFO] Meng-generate {target_corpus_size} kalimat Cerita Panji ke `{seed_path}`...")
        from generate_dataset_2000 import build_dataset

        raw_rows = build_dataset(target_total=target_corpus_size, seed=2026)
        with seed_path.open("w", encoding="utf-8") as f:
            for r in raw_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    docs = build_mongodb_documents(raw_rows)
    print(f"[OK] Mode TANPA MongoDB: memuat {len(docs)} dokumen langsung dari `{seed_path}`.")
    return docs


def run_pipeline(cfg: Dict[str, Any] = CONFIG) -> Dict[str, Any]:
    use_mongodb = cfg.get("use_mongodb", True)
    client = None
    if use_mongodb:
        mongo_uri = resolve_mongo_uri(cfg["mongo_uri"])
        client, raw_docs = load_annotated_events_from_mongodb(
            mongo_uri=mongo_uri,
            db_name=cfg["db_name"],
            collection_name=cfg["source_collection"],
            auto_seed_if_empty=cfg["auto_seed_if_empty"],
            seed_source_path=cfg["seed_source_path"],
            target_corpus_size=cfg.get("target_corpus_size", 2000),
        )
    else:
        raw_docs = load_annotated_events_from_jsonl_only(
            seed_source_path=cfg["seed_source_path"],
            target_corpus_size=cfg.get("target_corpus_size", 2000),
        )

    # 1. Stratified Split 70% / 15% / 15%
    splits = stratified_split_70_15_15(
        raw_docs,
        train_ratio=cfg["train_ratio"],
        val_ratio=cfg["val_ratio"],
        test_ratio=cfg["test_ratio"],
        seed=cfg["seed"],
    )
    print(
        f"[OK] Stratified Split selesai -> "
        f"Train={len(splits['train'])}, Validation={len(splits['validation'])}, Test={len(splits['test'])}"
    )

    # 2. Konversi BIO Task 1 (Trigger) & Task 2 (Trigger-Conditioned Argument)
    task1_all: List[Dict[str, Any]] = []
    task2_all: List[Dict[str, Any]] = []
    all_warnings: List[str] = []
    total_conflicts = 0

    for split_name in ("train", "validation", "test"):
        for doc in splits[split_name]:
            parsed = parse_document_spans(doc)
            all_warnings.extend(parsed["warnings"])

            t1_rec, c1 = build_task1_trigger_record(parsed, split_name)
            t2_recs, c2 = build_task2_argument_records(
                parsed,
                split_name,
                trg_open=cfg["trg_open"],
                trg_close=cfg["trg_close"],
            )
            total_conflicts += c1 + c2
            task1_all.append(t1_rec)
            task2_all.extend(t2_recs)

    print(
        f"[OK] Konversi BIO selesai -> Task 1: {len(task1_all)} kalimat | "
        f"Task 2: {len(task2_all)} instans event | Warnings: {len(all_warnings)} | Konflik BIO: {total_conflicts}"
    )

    # Bangun kamus label BIO
    trig_labels, trig_l2i, trig_i2l = build_label_vocab(task1_all)
    arg_labels, arg_l2i, arg_i2l = build_label_vocab(task2_all)

    # 3. Subword Alignment dengan `indolem/indobert-base-uncased`
    tokenizer = load_indobert_tokenizer(
        tokenizer_name=cfg["tokenizer_name"],
        trg_open=cfg["trg_open"],
        trg_close=cfg["trg_close"],
    )

    for rec in task1_all:
        rec["bio_label_ids"] = [trig_l2i[l] for l in rec["bio_labels"]]
        rec["subword_alignment"] = align_subword_labels(
            tokens=rec["tokens"],
            bio_labels=rec["bio_labels"],
            tokenizer=tokenizer,
            label2id=trig_l2i,
            max_length=cfg["max_length"],
            pad_to_max_length=cfg["pad_to_max_length"],
            subtoken_strategy=cfg["subtoken_strategy"],
        )

    for rec in task2_all:
        rec["bio_label_ids"] = [arg_l2i[l] for l in rec["bio_labels"]]
        rec["subword_alignment"] = align_subword_labels(
            tokens=rec["tokens"],
            bio_labels=rec["bio_labels"],
            tokenizer=tokenizer,
            label2id=arg_l2i,
            max_length=cfg["max_length"],
            pad_to_max_length=cfg["pad_to_max_length"],
            subtoken_strategy=cfg["subtoken_strategy"],
        )

    print("[OK] Subword Alignment selesai untuk seluruh record Task 1 dan Task 2.")

    # Ringkasan distribusi event_type per split
    split_event_dist: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "validation", "test"):
        cnt = collections.Counter(
            ev["event_type"] for d in splits[split_name] for ev in d.get("events", [])
        )
        cnt["NO_EVENT_SENTENCES"] = sum(1 for d in splits[split_name] if not d.get("events"))
        split_event_dist[split_name] = dict(sorted(cnt.items()))

    metadata_doc = {
        "_id": "dataset_splits_metadata",
        "record_type": "metadata",
        "split": "all",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_collection": (
            f"{cfg['db_name']}.{cfg['source_collection']}"
            if use_mongodb
            else cfg["seed_source_path"]
        ),
        "tokenizer_name": cfg["tokenizer_name"],
        "tokenizer_vocab_size": len(tokenizer),
        "special_markers": [cfg["trg_open"], cfg["trg_close"]],
        "max_length": cfg["max_length"],
        "subtoken_strategy": cfg["subtoken_strategy"],
        "seed": cfg["seed"],
        "split_counts": {
            "task1_trigger": {
                s: sum(1 for r in task1_all if r["split"] == s)
                for s in ("train", "validation", "test")
            },
            "task2_argument": {
                s: sum(1 for r in task2_all if r["split"] == s)
                for s in ("train", "validation", "test")
            },
        },
        "event_type_distribution": split_event_dist,
        "trigger_labels": trig_labels,
        "trigger_label2id": trig_l2i,
        "trigger_id2label": {str(k): v for k, v in trig_i2l.items()},
        "arg_labels": arg_labels,
        "arg_label2id": arg_l2i,
        "arg_id2label": {str(k): v for k, v in arg_i2l.items()},
        "conversion_warnings": len(all_warnings),
        "bio_conflicts": total_conflicts,
    }

    # 4a. Simpan ke MongoDB `panji_event_db.dataset_splits` (jika use_mongodb=True)
    if use_mongodb and client is not None:
        save_splits_to_mongodb(
            client=client,
            db_name=cfg["db_name"],
            collection_name=cfg["target_collection"],
            task1_records=task1_all,
            task2_records=task2_all,
            metadata_doc=metadata_doc,
            replace_existing=cfg["replace_existing_splits"],
        )
        client.close()
    else:
        print("[INFO] Mode TANPA MongoDB aktif -> melewati penyimpanan ke server MongoDB.")

    # 4b. Ekspor cadangan `.jsonl` ke Google Drive (atau fallback lokal)
    export_dir = resolve_export_dir(cfg)
    exported_files = export_backups_to_drive(export_dir, task1_all, task2_all, metadata_doc)

    # Cetak contoh hasil alignment untuk inspeksi cepat
    sample_t2 = task2_all[0]
    print("\n=== CONTOH INSPEKSI SUBWORD ALIGNMENT (TASK 2) ===")
    print("Kalimat bertanda :", sample_t2["marked_text"])
    pairs = [
        (tok, lab)
        for tok, lab in zip(
            sample_t2["subword_alignment"]["subtokens"],
            sample_t2["subword_alignment"]["aligned_labels"],
        )
        if tok != "[PAD]"
    ]
    for tok, lab in pairs[:25]:
        lab_str = "-100" if lab == -100 else arg_i2l[lab]
        print(f"  {tok:18s} -> {lab_str} ({lab})")

    return {
        "metadata": metadata_doc,
        "exported_files": [str(p) for p in exported_files],
    }


if __name__ == "__main__":
    run_pipeline(CONFIG)
