# panji-event

Identifikasi **event** (trigger + tipe) dan **argumen** (role) pada teks cerita Panji dengan pendekatan
*sequence labeling*. Implementasi **Judul 4** pada panduan Capstone Project Ganjil 2026/2027, Sistem Informasi FTIK
UNP Kediri (Dr. Erna Daniati, S.Kom., M.Kom.).

```
Teks → tokenisasi → [Tahap 1] trigger BIO + tipe → (per trigger) [Tahap 2] argumen BIO + role → event JSON
```

Dua tahap dipakai agar kalimat multi-event tidak menukar role: tahap 2 menerima kalimat dengan trigger diapit
`[TRG] … [/TRG]`, satu instans per event.

## Status (baca dulu)

| Hal | Status |
|---|---|
| Unit test, lint, API, CLI | ✅ lulus di sandbox pengembangan (Python 3.12) |
| Jalur transformer | ✅ teruji dengan **BERT mini lokal** (bobot acak); IndoBERT/XLM-R **asli belum pernah dijalankan** |
| Data | ⚠️ hanya **data dummy**; belum ada korpus Panji beranotasi |
| `Dockerfile` | ⚠️ **belum pernah di-build** (tidak ada Docker di lingkungan pengembangan) |
| GitHub Actions | ⚠️ **belum pernah dijalankan** |
| Python 3.10/3.11 | ⚠️ hanya dijaga lewat target lint; belum diuji (CI akan menguji) |
| Model/dataset card | 📝 draf; angka evaluasi sengaja dikosongkan sampai ada hasil pada data nyata |

## Struktur

```
src/panji_event/
  text.py  data.py  dummy.py        tokenisasi, konversi anotasi→BIO, split per cerita, data dummy
  metrics.py  errors.py             metrik span-level & e2e, kesepakatan annotator, error analysis
  models/crf.py  models/transformer.py   baseline CRF; IndoBERT/XLM-R (+CRF)
  pipeline.py  persistence.py       inferensi dua tahap, simpan/muat artefak + checksum
  train.py  predict.py              CLI (panji-train, panji-predict)
  serving/api.py                    FastAPI (/health, /ready, /v1/extract)
configs/   default.yaml (eksperimen penuh)  smoke.yaml (uji cepat tanpa torch)
tests/     unit test (cakupan ±96%)
docs/      ANNOTATION_GUIDELINE.md  DATASET_CARD.md  MODEL_CARD.md
notebooks/ versi walkthrough untuk Colab (bukan sumber kebenaran)
```

## Mulai cepat

```bash
python -m venv .venv && source .venv/bin/activate
make install                 # inti + dev + serve (tanpa torch)
make test                    # unit test
make smoke                   # pipeline penuh dengan data dummy (CRF saja, tanpa unduhan)
```

Untuk model transformer: `make install-all` (butuh torch; di server tanpa GPU pasang torch CPU lebih dulu dari
`https://download.pytorch.org/whl/cpu`).

## Menjalankan pada korpus asli

1. Siapkan `data/panji_event_annotations.jsonl` (format di bawah). **Jangan di-commit** (lihat `data/README.md`).
2. `panji-train --config configs/default.yaml` (sesuaikan `experiments`; hapus yang tidak perlu agar cepat).
3. Keluaran di `runs/<timestamp>/`: `results.csv`, `error_analysis_best.csv`, `run_info.json` (konfigurasi, SHA-256
   data, versi paket, commit git, ukuran split), dan `best_model/` (artefak + `manifest.json`).

Perilaku penting `panji-train`:
- **Gagal** bila rasio anotasi yang tidak cocok dengan teks melebihi `data.max_warning_rate` (default 1%).
- Split **per cerita** (`doc_id`) agar kalimat satu cerita tidak tersebar ke train dan test.
- Model terbaik dipilih dari **skor DEV** (`DEV E2E Event F1`), bukan test. Test dilaporkan sekali, apa adanya.

### Format anotasi (JSONL, satu objek per baris)

```json
{"doc_id": "cerita_001",
 "text": "Raden Panji berangkat dari Jenggala ke Kediri untuk mencari Dewi Sekartaji.",
 "events": [
   {"trigger": "berangkat", "event_type": "MOVEMENT",
    "arguments": [{"text": "Raden Panji", "role": "Agent"}, {"text": "Jenggala", "role": "Source"},
                  {"text": "Kediri", "role": "Destination"},
                  {"text": "mencari Dewi Sekartaji", "role": "Purpose"}]},
   {"trigger": "mencari", "event_type": "SEARCH",
    "arguments": [{"text": "Raden Panji", "role": "Agent"}, {"text": "Dewi Sekartaji", "role": "Theme"}]}]}
```
Aturan lengkap pelabelan: `docs/ANNOTATION_GUIDELINE.md`.

## Inferensi

```bash
panji-predict --model-dir runs/<run>/best_model --text "Raden Panji pergi ke Daha."
```

```python
from panji_event.pipeline import EventExtractor

EventExtractor.load("runs/<run>/best_model").extract("Raden Panji pergi ke Daha.")
```

### API

```bash
PANJI_MODEL_DIR=runs/<run>/best_model uvicorn panji_event.serving.api:app --port 8000
curl -X POST localhost:8000/v1/extract -H 'content-type: application/json' \
     -d '{"text": "Dewi Sekartaji ditemukan di hutan."}'
```
`/health` (liveness), `/ready` (503 bila model belum dimuat), `/v1/extract`. Proses **gagal start** bila artefak
rusak. Batas panjang teks: `PANJI_MAX_CHARS` (default 5000). Dokumentasi interaktif di `/docs`.

### Docker (belum teruji, lihat Status)

```bash
docker build -t panji-event:0.1.0 .
docker run --rm -p 8000:8000 -v "$PWD/runs/<run>/best_model:/models/best_model:ro" panji-event:0.1.0
```
Model tidak dibakar ke citra; di-mount saat runtime. Container berjalan sebagai non-root.

## Kualitas, reprodusibilitas, keamanan

- **Pengujian**: `make test` / `make cov`. Uji transformer memakai BERT mini lokal sehingga tidak perlu jaringan.
- **Lint/format**: `make lint` (ruff); pasang `pre-commit install` untuk otomatis.
- **Reprodusibilitas**: seed tunggal pada konfigurasi; `constraints-tested.txt` mencatat versi paket yang teruji;
  `run_info.json` merekam lingkungan dan hash data. Hasil pada GPU bisa sedikit berbeda antar-perangkat keras.
- **Integritas artefak**: `manifest.json` memuat SHA-256 tiap berkas, diverifikasi saat memuat. Ini mendeteksi berkas
  rusak, **bukan** artefak berbahaya: baseline CRF disimpan dengan `joblib` (pickle). **Muat artefak hanya dari
  sumber tepercaya.** Bobot transformer dimuat dengan `torch.load(weights_only=True)`.
- **Data & lisensi**: pastikan izin/hak cipta korpus (lihat `docs/DATASET_CARD.md`). Repositori ini sengaja belum
  menyertakan `LICENSE`; pilih sesuai kebijakan perusahaan.

## Batasan yang diketahui

- Hanya level **kalimat**: tidak ada penautan antar-kalimat/coreference ("ia", "sang pangeran" dianotasi sebagai
  teks permukaan apa adanya).
- Pemisah kalimat (`split_sentences`) sederhana; singkatan ber-titik ("Dr.") akan memotong kalimat. Segmentasikan
  korpus pada tahap preprocessing.
- Event implisit (tanpa trigger eksplisit) dan event bersarang belum didukung.
- API tidak punya autentikasi, rate limiting, atau metrik Prometheus; tempatkan di balik API gateway/ingress.
  Inferensi diserialkan dengan kunci sederhana (cukup untuk demo/beban rendah, bukan untuk throughput tinggi).
- Kinerja pada teks Panji sungguhan **belum diketahui**.

## Sebelum dianggap siap produksi

1. Korpus beranotasi nyata + double annotation (`iaa_report`) + dataset card terisi.
2. Jalankan `configs/default.yaml` pada IndoBERT/XLM-R asli; isi `docs/MODEL_CARD.md` dengan hasil sebenarnya.
3. Build Docker dan jalankan CI di GitHub/GitLab perusahaan; sesuaikan dengan standar internal (registry, SAST,
   pemindaian dependensi, kebijakan lisensi).
4. Tentukan observabilitas (log terstruktur, metrik, alert) dan kebijakan retensi data input.
