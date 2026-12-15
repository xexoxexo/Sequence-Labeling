# Identifikasi Event dan Argumen pada Teks Cerita Panji Menggunakan Pendekatan *Sequence Labeling*

**Capstone Project Ganjil 2026/2027 · Program Studi Sistem Informasi · FTIK Universitas Nusantara PGRI (UNP) Kediri**  
*Berdasarkan Panduan Penelitian Capstone Project (Judul 4) — Dr. Erna Daniati, S.Kom., M.Kom.*

Repositori ini berisi implementasi lengkap *end-to-end* untuk ekstraksi peristiwa (*Event Extraction*) pada teks narasi **Cerita Panji** berbahasa Indonesia menggunakan pendekatan **Sequence Labeling (BIO Tagging)** dua tahap, terintegrasi dengan **MongoDB**, **Hugging Face Transformers (`indolem/indobert-base-uncased` & `xlm-roberta-base`)**, dan **Google Colab**.

---

## Daftar Isi
- [Ringkasan Arsitektur](#-ringkasan-arsitektur)
- [Struktur Repositori](#-struktur-repositori)
- [Spesifikasi Dataset Cerita Panji (2.000 Kalimat)](#-spesifikasi-dataset-cerita-panji-2000-kalimat)
- [Skema Sequence Labeling & Subword Alignment](#-skema-sequence-labeling--subword-alignment)
- [Cara Menjalankan di Google Colab (2 Opsi)](#-cara-menjalankan-di-google-colab-2-opsi)
- [Cara Menjalankan Skrip via Terminal Lokal](#-cara-menjalankan-skrip-via-terminal-lokal)
- [Desain Eksperimen & Metrik Evaluasi](#-desain-eksperimen--metrik-evaluasi)
- [Output Artefak (MongoDB & Google Drive)](#-output-artefak-mongodb--google-drive)

---

## Ringkasan Arsitektur

Karena satu kalimat dalam narasi Cerita Panji sering memuat lebih dari satu peristiwa (*multi-event*), sistem ini menggunakan arsitektur **Sequence Labeling Dua Tahap** (*Trigger Detection* → *Trigger-Conditioned Argument Extraction*):

```text
Sumber Data (2.000 Kalimat Cerita Panji · 3.440 Event)
  ├── Mode 1 (use_mongodb=True)  : MongoDB `panji_event_db.annotated_events`
  └── Mode 2 (use_mongodb=False) : File JSONL `panji_event_annotations.jsonl`
         │
         ▼
1. Stratified Split (70% Train = 1.400 | 15% Validation = 300 | 15% Test = 300)
   Berdasarkan distribusi `event_type` (termasuk kelas minoritas & kalimat non-event)
         │
         ▼
2. Konversi ke 2 Format Sequence Labeling Skema BIO (B-, I-, O)
   ├── Task 1 — Trigger Detection:
   │     Tokenisasi kata → label B-<EVENT_TYPE>, I-<EVENT_TYPE>, O
   └── Task 2 — Trigger-Conditioned Argument Extraction:
         Sisipkan marker [TRG] ... [/TRG] per trigger → label B-<ROLE>, I-<ROLE>, O
         │
         ▼
3. Subword Alignment (`indolem/indobert-base-uncased`)
   • [TRG] dan [/TRG] didaftarkan sebagai `additional_special_tokens`
   • [CLS], [SEP], [PAD] → label -100
   • Subtoken pertama kata → label BIO asli
   • Subtoken lanjutan (##...) → label -100 (agar evaluasi span tidak terdistorsi)
         │
         ▼
4. Penyimpanan Data Siap Latih
   • MongoDB : `panji_event_db.dataset_splits` (jika use_mongodb=True)
   • Backup  : Google Drive / lokal (`*.jsonl` + `label_mappings_and_metadata.json`)
         │
         ▼
5. Pelatihan, Ablasi & Evaluasi Model Sequence Labeling
   • Baseline Klasik : CRF (sklearn-crfsuite)
   • Baseline Neural : BiLSTM-CRF
   • Transformer     : IndoBERT + Softmax, IndoBERT + CRF, XLM-R + Softmax
   • Ablation Study  : IndoBERT tanpa penanda [TRG] ... [/TRG]
         │
         ▼
6. Evaluasi Span-Level, Confusion Matrix, Error Analysis & Ekspor Model Terbaik
```

---

## Struktur Repositori

```text
Sequence-Labeling/
├── README.md                                              # Dokumentasi utama repositori
└── extraction-pnji/
    ├── Panji_Event_Extraction_Sequence_Labeling.ipynb     # Notebook utama Google Colab (end-to-end)
    ├── colab_prepare_sequence_labeling_mongodb.py         # Skrip pipeline preprocessing MongoDB/JSONL -> BIO & Subword
    ├── seed_mongodb.py                                    # Skrip konversi & seeder dataset ke MongoDB
    ├── generate_dataset_2000.py                           # Generator deterministik 2.000 kalimat Cerita Panji (lore-accurate)
    ├── panji_event_annotations.jsonl                      # Dataset utama (2.000 kalimat unik, 3.440 event)
    ├── roadmapjobdesk.md                                  # Roadmap pengerjaan mingguan tim Capstone
    ├── mongodb/
    │   ├── annotated_events.json                          # Format JSON Array siap impor via MongoDB Compass
    │   └── annotated_events_mongoimport.jsonl             # Format NDJSON siap impor via `mongoimport`
    └── dummy/
        └── panji_dummy_corpus.jsonl                       # Data dummy awal (240 kalimat, hanya arsip referensi)
```

---

## Spesifikasi Dataset Cerita Panji (2.000 Kalimat)

Dataset utama pada `extraction-pnji/panji_event_annotations.jsonl` disusun secara *lore-accurate* mengikuti alur tokoh, kerajaan, sekutu, antagonis, dan penyamaran dari **10 lakon kanon Cerita Panji** (40 `doc_id`, masing-masing 50 kalimat):

1. **`panji_semirang`** — *Hikayat Panji Semirang* (Galuh Candrakirana / Panji Semirang, Raden Inu Kertapati / Panji Jayeng Kesuma, Paduka Liku, Raja Mataun)
2. **`panji_asmarabangun`** — *Panji Asmarabangun* (Raden Panji Asmarabangun, Dewi Sekartaji, Prabu Klana Sewandana, Patih Bujangganong, Dewi Kilisuci)
3. **`panji_angreni`** — *Panji Angreni* (Raden Panji Inu Kertapati, Dewi Angreni, Prabu Lembu Amiluhur, Raden Brajanata, Prasanta, Bancak & Doyok)
4. **`panji_jayakusuma`** — *Panji Jayakusuma* (Pengembaraan ke Gegelang & Ngurawan bersama Punta & Kertala menghadapi Raja Lasem)
5. **`panji_kuda_narawangsa`** — *Panji Kuda Narawangsa* (Penyamaran Dewi Sekartaji sebagai Raden Kuda Narawangsa di Jenggala)
6. **`ande_ande_lumut`** — *Ande-Ande Lumut* (Ande-Ande Lumut, Klenting Kuning, Mbok Randa Dadapan, Klenting Abang/Ijo/Biru, Yuyu Kangkang)
7. **`keong_mas`** — *Keong Mas* (Dewi Candrakirana, Dewi Galuh Ajeng, Nenek Sihir, Mbok Randa Dadapan, Raden Inu Kertapati)
8. **`cekel_wanengpati`** — *Cekel Wanengpati* (Pengabdian Cekel Wanengpati di Daha menumpas pasukan Raja Lasem)
9. **`panji_laras`** — *Panji Laras / Cindelaras* (Raden Putra, Permaisuri Jenggala, Panji Laras, Ayam Jago Sakti)
10. **`panji_wulung`** — *Panji Wulung* (Raden Panji Wulung dari Sokadana, Prabu Dewakeswari, Janggala & Janggali, Putri Andayaningrat dari Cempa)

### Statistik Ringkas Dataset
| Parameter | Nilai |
|---|---|
| Total Kalimat Unik | **2.000 kalimat** (0 duplikat) |
| Total Event (Trigger) | **3.440 event** (~1,72 event/kalimat) |
| Pembagian Stratified Split | **1.400 Train (70%) / 300 Validation (15%) / 300 Test (15%)** |
| Support Test Set — Task 1 (Trigger) | **514 event** |
| Support Test Set — Task 2 (Argument) | **1.645 argumen** |
| Validasi Span & Konversi BIO | **0 warning konversi · 0 konflik span BIO** |

### Skema 10 Event Type & 10 Argument Role
| Event Type | Deskripsi Singkat | Argument Role | Deskripsi Peran |
|---|---|---|---|
| `MOVEMENT` | Perpindahan/perjalanan tokoh | `Agent` | Pelaku tindakan/peristiwa |
| `SEARCH` | Pencarian tokoh/jejak/benda | `Patient` | Pihak yang dikenai tindakan |
| `MEETING` | Pertemuan atau menghadap raja | `Theme` | Objek/tokoh yang dicari/dibawa/ditemukan |
| `COMMUNICATION` | Penyampaian pesan, kabar, utusan | `Source` | Lokasi asal keberangkatan |
| `CONFLICT` | Pertempuran, penyerangan, fitnah | `Destination` | Lokasi tujuan perpindahan |
| `DISGUISE` | Penyamaran / pergantian nama/wujud | `Location` | Lokasi berlangsungnya peristiwa |
| `MARRIAGE_RELATION` | Pinangan, pertunangan, pernikahan | `Instrument` | Kendaraan, senjata, atau alat |
| `EMOTION_STATE` | Kondisi emosi (rindu, sedih, murka) | `Time` | Keterangan waktu kejadian |
| `DISCOVERY` | Penemuan / pengenalan identitas | `Purpose` | Maksud atau tujuan tindakan |
| `COMMAND_ORDER` | Titah, perintah, atau penugasan | `Recipient` | Penerima pesan atau perintah |

### Contoh Format Data Mentah (`panji_event_annotations.jsonl`)
```json
{
  "doc_id": "ande_ande_lumut_01",
  "text": "Dalam pengembaraannya mencari Dewi Sekartaji, Raden Panji Asmarabangun tiba di Desa Dadapan yang tenang.",
  "events": [
    {
      "trigger": "mencari",
      "event_type": "SEARCH",
      "arguments": [
        {"text": "Raden Panji Asmarabangun", "role": "Agent"},
        {"text": "Dewi Sekartaji", "role": "Theme"}
      ]
    },
    {
      "trigger": "tiba",
      "event_type": "MOVEMENT",
      "arguments": [
        {"text": "Raden Panji Asmarabangun", "role": "Agent"},
        {"text": "Desa Dadapan", "role": "Destination"}
      ]
    }
  ]
}
```

---

## Skema Sequence Labeling & Subword Alignment

### 1. Task 1 (Trigger Detection) & Task 2 (Trigger-Conditioned Argument Extraction)
Contoh kalimat: `"Panji pergi ke Kediri."`
- **Task 1 (Trigger BIO):**
  - `["Panji", "pergi", "ke", "Kediri", "."]` → `["O", "B-MOVEMENT", "O", "O", "O"]`
- **Task 2 (Argument BIO dengan marker `[TRG]` dan `[/TRG]`):**
  - `["Panji", "[TRG]", "pergi", "[/TRG]", "ke", "Kediri", "."]` → `["B-Agent", "O", "O", "O", "O", "B-Destination", "O"]`

### 2. Aturan Subword Alignment (`indolem/indobert-base-uncased`)
- Marker `[TRG]` dan `[/TRG]` ditambahkan sebagai `additional_special_tokens` (embedding di-*resize*) agar tidak terpecah menjadi subword.
- Token khusus `[CLS]`, `[SEP]`, dan `[PAD]` diberi label **`-100`**.
- **Subtoken pertama** setiap kata menerima ID label BIO asli (`B-`, `I-`, atau `O`).
- **Subtoken lanjutan (`##...`)** diberi label **`-100`** (`subtoken_strategy="ignore"`, default) agar perhitungan *loss* dan evaluasi berbasis span (`seqeval`) tidak terdistorsi oleh jumlah pecahan kata. *(Tersedia juga opsi `subtoken_strategy="propagate_i"` untuk pelabelan `I-` konsisten).*

---

## Cara Menjalankan di Google Colab (2 Opsi)

1. Buka [Google Colab](https://colab.research.google.com/) → klik **File → Upload notebook** → pilih `extraction-pnji/Panji_Event_Extraction_Sequence_Labeling.ipynb`.
2. Ubah runtime ke GPU: klik **Runtime → Change runtime type** → pilih **Python 3** + **T4 GPU** → **Save**.

Selanjutnya pilih **salah satu** dari dua opsi berikut:

### Opsi A — Dengan MongoDB Atlas (`"use_mongodb": True`, Default)
1. Buat cluster gratis **M0** di [MongoDB Atlas](https://www.mongodb.com/atlas), buat *Database User*, dan tambahkan `0.0.0.0/0` pada menu **Network Access**.
2. Di Google Colab, buka ikon **Kunci (Secrets)** di sidebar kiri → klik **+ Add new secret**:
   - **Name:** `MONGO_URI`
   - **Value:** `mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority`
   - Aktifkan saklar **Notebook access**.
3. Pastikan di Bagian 1 pada `CFG` tertulis `"use_mongodb": True`.
4. Klik **Runtime → Run all** (izinkan akses Google Drive saat diminta):
   - Notebook otomatis mengisi/meng-upgrade koleksi `panji_event_db.annotated_events` menjadi **2.000 dokumen** (tanpa perlu upload file `.jsonl` manual).
   - Hasil split & alignment otomatis disimpan ke `panji_event_db.dataset_splits` serta dicadangkan ke Google Drive.

### Opsi B — Tanpa MongoDB (`"use_mongodb": False`)
Jika ingin menjalankan seluruh eksperimen langsung dari file `.jsonl` tanpa server/akun MongoDB:
1. Pada sel konfigurasi `CFG` di **Bagian 1**, ubah 1 baris:
   ```python
   "use_mongodb": False,
   ```
2. *(Opsional)* Unggah `panji_event_annotations.jsonl` ke panel **Files** di kiri Colab (jika tidak diunggah, notebook otomatis men-generate 2.000 kalimat yang identik).
3. Klik **Runtime → Run all**. Seluruh proses split, BIO tagging, subword alignment, training 6 model, evaluasi, dan penyimpanan model berjalan penuh menggunakan file `.jsonl` & Google Drive.

---

## Cara Menjalankan Skrip via Terminal Lokal

Masuk ke folder `extraction-pnji` terlebih dahulu:
```bash
cd extraction-pnji
pip install pymongo transformers scikit-learn seqeval sklearn-crfsuite pytorch-crf pandas matplotlib seaborn joblib
```

1. **Regenerasi Dataset 2.000 Kalimat & File Impor MongoDB:**
   ```bash
   python generate_dataset_2000.py
   ```
2. **Seed Dataset ke Server MongoDB Atlas / Lokal:**
   ```bash
   python seed_mongodb.py --uri "mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/" --seed
   ```
3. **Jalankan Pipeline Persiapan Dataset Sequence Labeling (Standalone):**
   ```bash
   # Dengan MongoDB:
   export MONGO_URI="mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/"   # PowerShell: $env:MONGO_URI="..."
   python colab_prepare_sequence_labeling_mongodb.py
   ```
   *(Untuk mode tanpa MongoDB pada skrip `.py`, ubah `"use_mongodb": False` di dictionary `CONFIG` pada `colab_prepare_sequence_labeling_mongodb.py`.)*

---

## Desain Eksperimen & Metrik Evaluasi

### Model yang Dibandingkan
1. **CRF (`sklearn-crfsuite`)** — Baseline klasik berbasis fitur leksikal, konteks kata, jarak ke trigger, dan *gazetteer* gelar/kerajaan Panji.
2. **BiLSTM-CRF** — Baseline neural sequence labeling.
3. **IndoBERT (`indolem/indobert-base-uncased`) + Softmax** — Fine-tuning IndoBERT untuk token classification.
4. **IndoBERT (`indolem/indobert-base-uncased`) + CRF** — IndoBERT dengan layer transisi CRF tingkat kata.
5. **XLM-RoBERTa (`xlm-roberta-base`) + Softmax** — Model transformer multilingual pembanding.
6. **Ablasi: IndoBERT + Softmax (tanpa `[TRG]` marker)** — Menguji kontribusi penanda posisi trigger pada kalimat *multi-event*.

### Metrik Evaluasi (Berbasis Span / Entity-Level)
- **Trigger ID F1 & Trigger Classification F1** — Ketepatan batas span trigger dan klasifikasi tipe event.
- **Argument ID F1 & Argument Role F1** — Ketepatan batas span argumen dan klasifikasi role (dengan trigger gold).
- **E2E Trigger F1 & E2E Arg→Trigger F1** — Evaluasi pipeline berantai dari hasil prediksi tahap 1 ke tahap 2.
- **E2E Event F1 (*Exact Match*)** — Satu event hanya dihitung benar apabila **tipe event, span trigger, serta seluruh pasangan `(role, span argumen)`** cocok persis dengan anotasi emas (*gold*).
- **Confusion Matrix & Error Analysis** — Matriks kebingungan antar-tipe event serta ekstraksi tabel analisis kesalahan otomatis pada data uji.

---

## Output Artefak (MongoDB & Google Drive)

Setelah pipeline dan notebook selesai dijalankan, artefak penelitian tersimpan secara terstruktur di dua lokasi:

1. **MongoDB (`panji_event_db`)** *(saat `use_mongodb=True`)*:
   - `annotated_events`: 2.000 dokumen kalimat Cerita Panji beranotasi.
   - `dataset_splits`: dokumen metadata label + 2.000 record `task1_trigger` + 3.440 record `task2_argument` lengkap dengan hasil `subword_alignment`.
2. **Google Drive (`MyDrive/Panji_Sequence_Labeling/`)**:
   - `panji_event_annotations_2000.jsonl`: cadangan korpus utuh 2.000 kalimat.
   - `dataset_splits/`:
     - `task1_trigger_train.jsonl`, `task1_trigger_validation.jsonl`, `task1_trigger_test.jsonl`
     - `task2_argument_train.jsonl`, `task2_argument_validation.jsonl`, `task2_argument_test.jsonl`
     - `label_mappings_and_metadata.json` *(kamus `label2id`/`id2label`, konfigurasi tokenizer, dan statistik distribusi split)*
   - `panji_event_model/`: bobot model terbaik (`trig.pt`, `arg.pt` / `.joblib`), tokenizer, dan `config.json` yang siap dimuat ulang menggunakan fungsi `load_artifacts()` untuk sistem demo aplikasi web.
