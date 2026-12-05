# Identifikasi Event dan Argumen pada Teks Panji Menggunakan Pendekatan Sequence Labeling

Repositori ini berisi kode sumber, skema anotasi, pipeline pemrosesan data berbasis **MongoDB**, serta implementasi model **Sequence Labeling** untuk mengekstraksi *event trigger* dan *argument role* pada korpus teks **Cerita Panji**.

## 📋 Deskripsi Penelitian

Penelitian ini memformulasikan tugas *Event Extraction* pada narasi sastra klasik/transliterasi **Cerita Panji** sebagai tugas pelabelan urutan token (**Sequence Labeling**) menggunakan skema tagging **BIO** (*Beginning, Inside, Outside*).

Untuk mengelola struktur data semi-terstruktur (kalimat asli, hasil normalisasi filologis, tokenisasi subword, label BIO bertingkat, hingga dokumen JSON hasil ekstraksi multi-event), sistem ini memanfaatkan **MongoDB** sebagai penyimpanan korpus, dataset beranotasi, serta log hasil inferensi.

### Rumusan Masalah

> *Bagaimana pendekatan sequence labeling dapat digunakan untuk mengidentifikasi event trigger dan argument role secara akurat dalam teks narasi Cerita Panji?*

## 🔄 Flowchart Alur Kerja Sistem & Penelitian

### 1. Flowchart Pipeline Sequence Labeling & MongoDB

```mermaid
flowchart TD
    A[("Korpus Teks Cerita Panji<br/>(Teks Asli / Transliterasi / Normalisasi)")] --> B["Preprocessing Teks<br/>(Pembersihan, Segmentasi Kalimat, Tokenisasi)"]
    B --> C["Anotasi & Konversi Label BIO<br/>(Trigger & Argument Role)"]
    C --> D[("MongoDB: Koleksi raw_corpus<br/>& annotated_sequences")]
    D --> E["Pembagian Dataset<br/>(Train 70% / Val 15% / Test 15%)"]
    E --> F["Pelatihan & Fine-Tuning Model<br/>(CRF, BiLSTM-CRF, IndoBERT / BERT+CRF)"]
    F --> G["Evaluasi Span-Level & End-to-End<br/>(Precision, Recall, F1, Error Analysis)"]
    G --> H{"Performa Memenuhi<br/>Target?"}
    H -- "Belum (Iterasi)" --> C
    H -- "Sudah" --> I["Inference & Event Mapping<br/>(Rekonstruksi Trigger & Argumen)"]
    I --> J[("MongoDB: Koleksi extracted_events")]
    J --> K["Demo Aplikasi / Visualisasi Hasil"]
```

### 2. Flowchart Alur Iteratif Sprint Penelitian (Capstone Project)

```mermaid
flowchart LR
    S1["Sprint 1: Fondasi<br/>& Skema Event"] --> S2["Sprint 2: Korpus<br/>& Pilot Anotasi"]
    S2 --> S3["Sprint 3: Anotasi Awal<br/>& Format BIO/MongoDB"]
    S3 --> S4["Sprint 4: Baseline Model<br/>(CRF / BiLSTM-CRF)"]
    S4 --> S5["Sprint 5: Model Utama<br/>(IndoBERT / BERT+CRF)"]
    S5 --> S6["Sprint 6: Perluasan Data<br/>& Perbaikan Anotasi"]
    S6 --> S7["Sprint 7: Evaluasi Akhir<br/>& Ablation Study"]
    S7 --> S8["Sprint 8: Demo,<br/>Dokumentasi & Laporan"]
    S6 -.-> S3
```

## 🏗️ Arsitektur Sistem & Alur Pipeline

```text
Korpus Cerita Panji (Teks Asli / Transliterasi)
       │
       ▼
[ Preprocessing & Normalisasi ] ──► MongoDB (Collection: `raw_corpus`)
       │
       ▼
[ Anotasi & Konversi Tag BIO ] ──► MongoDB (Collection: `annotated_sequences`)
       │
       ▼
[ Tokenisasi & Subword Alignment ]
       │
       ▼
[ Model Sequence Labeling ] (CRF / BiLSTM-CRF / IndoBERT + CRF)
       │
       ▼
[ Event Span Mapping & JSON Reconstruction ] ──► MongoDB (Collection: `extracted_events`)
```

### Arsitektur Demo Web (Capstone)

* **Frontend Web:** Antarmuka input teks Panji, *highlight* span argumen, tabel event, dan visualisasi relasi tokoh-lokasi.
* **Backend API (Laravel / FastAPI):** Mengelola permintaan ekstraksi dan komunikasi ke layanan inferensi model.
* **Model Service (Python):** Menjalankan inferensi model *Sequence Labeling* (*Trigger Detection* & *Trigger-Conditioned Argument Labeling*).
* **Database (MongoDB):** Menyimpan korpus mentah, dataset gold-standard BIO, histori prediksi, serta koreksi manual pengguna.

## 🏷️ Skema Anotasi Event & Argumen (BIO Tagging)

### 1. Kategori *Event Type* (Trigger)

| Event Type | Deskripsi | Contoh Trigger |
| :--- | :--- | :--- |
| `MOVEMENT` | Perpindahan tempat | *berangkat, pergi, tiba, kembali* |
| `SEARCH` | Usaha mencari tokoh/benda | *mencari, menyusul* |
| `MEETING` | Pertemuan antartokoh | *bertemu, menghadap, menyambut* |
| `COMMUNICATION` | Penyampaian informasi/pesan | *berkata, bertanya, mengutus* |
| `CONFLICT` | Pertentangan atau pertempuran | *menyerang, melawan, berperang* |
| `DISGUISE` | Penyamaran atau perubahan identitas | *menyamar, berganti nama* |
| `MARRIAGE_RELATION` | Relasi pernikahan/pertunangan | *menikah, bertunangan* |
| `EMOTION_STATE` | Kondisi emosional/keadaan | *rindu, sedih, marah* |
| `DISCOVERY` | Penemuan atau pengenalan identitas | *menemukan, mengenali* |
| `COMMAND_ORDER` | Perintah atau titah kerajaan | *memerintah, menitahkan* |

### 2. Peran Argumen (*Argument Role*)

* **`Agent`**: Pelaku tindakan (*Raden Panji*)
* **`Patient`**: Pihak yang dikenai tindakan (*musuh, utusan*)
* **`Theme`**: Objek/tokoh yang dicari atau dipindahkan (*Dewi Sekartaji, surat*)
* **`Source`**: Lokasi asal (*Jenggala*)
* **`Destination`**: Lokasi tujuan (*Kediri, Daha*)
* **`Instrument`**: Alat atau sarana (*kuda, pusaka*)
* **`Time`**: Penanda waktu (*malam hari, keesokan hari*)
* **`Purpose`**: Maksud atau tujuan tindakan (*mencari Dewi Sekartaji*)
* **`Recipient`**: Penerima pesan atau perintah (*prajurit, raja*)

### 3. Contoh Representasi Sequence Labeling (BIO)

Kalimat: *"Panji pergi ke Kediri."*

| Token | Label Trigger | Label Argument |
| :--- | :--- | :--- |
| `Panji` | `O` | `B-Agent` |
| `pergi` | `B-MOVEMENT` | `O` |
| `ke` | `O` | `O` |
| `Kediri` | `O` | `B-Destination` |

## 🗄️ Desain Skema Koleksi MongoDB

Data disimpan dalam database `panji_event_extraction` dengan struktur dokumen BSON/JSON sebagai berikut:

### Collection: `annotated_sequences`

Menyimpan korpus yang telah ditokenisasi beserta label BIO untuk *training* dan *evaluation*.

```json
{
  "_id": "ObjectId('...')",
  "sentence_id": "PNJ-001",
  "source_text": "Raden Panji berangkat dari Jenggala ke Kediri untuk mencari Dewi Sekartaji.",
  "normalized_text": "Raden Panji berangkat dari Jenggala ke Kediri untuk mencari Dewi Sekartaji.",
  "split": "train",
  "tokens": ["Raden", "Panji", "berangkat", "dari", "Jenggala", "ke", "Kediri", "untuk", "mencari", "Dewi", "Sekartaji", "."],
  "trigger_tags": ["O", "O", "B-MOVEMENT", "O", "O", "O", "O", "O", "B-SEARCH", "O", "O", "O"],
  "argument_tags": ["B-Agent", "I-Agent", "O", "O", "B-Source", "O", "B-Destination", "O", "O", "B-Theme", "I-Theme", "O"],
  "gold_events": [
    {
      "trigger": "berangkat",
      "event_type": "MOVEMENT",
      "arguments": [
        { "text": "Raden Panji", "role": "Agent" },
        { "text": "Jenggala", "role": "Source" },
        { "text": "Kediri", "role": "Destination" },
        { "text": "mencari Dewi Sekartaji", "role": "Purpose" }
      ]
    },
    {
      "trigger": "mencari",
      "event_type": "SEARCH",
      "arguments": [
        { "text": "Raden Panji", "role": "Agent" },
        { "text": "Dewi Sekartaji", "role": "Theme" }
      ]
    }
  ],
  "updated_at": "2026-12-05T16:00:00Z"
}
```

## 🧠 Model & Skenario Eksperimen

Penelitian ini membandingkan model *baseline* statistik hingga arsitektur *Transformer Sequence Labeling*:

1. **CRF (Conditional Random Fields):** *Baseline* klasik berbasis fitur leksikal dan morfologi.
2. **BiLSTM-CRF:** *Baseline* neural sequence labeling.
3. **BERT + Softmax:** Klasifikasi token berbasis representasi kontekstual.
4. **IndoBERT + CRF (Model Utama):** Menggabungkan pemahaman konteks bahasa Indonesia/sastra dari IndoBERT dengan lapisan CRF untuk menjaga validitas transisi tag `B-` dan `I-`.

### Strategi Penanganan Multi-Event

Untuk mengatasi kalimat yang memiliki lebih dari satu *event* (seperti contoh *berangkat* dan *mencari*), sistem menggunakan pendekatan **Trigger-Conditioned Sequence Labeling** dengan menyisipkan penanda khusus (`[TRG] trigger [/TRG]`) sebelum melakukan pelabelan argumen untuk masing-masing *trigger*.

### Metrik Evaluasi

* **Span/Entity-level Precision, Recall, & F1-Score**
* **Trigger Identification & Classification F1**
* **Argument Role Classification F1**
* **End-to-End Event Extraction Correctness**

## 📂 Struktur Direktori Repositori

```text
Sequence-Labeling/
├── extraction-pnji/           # Notebook eksperimen pelabelan sekuensial & pemodelan
├── data/                      # Sampel korpus mentah & ekspor BSON/JSONL
├── scripts/
│   ├── mongo_loader.py        # Utilitas koneksi, insert, & query dataset dari MongoDB
│   └── bio_converter.py       # Konversi hasil anotasi ke format BIO & subword alignment
├── api/                       # Layanan FastAPI untuk inferensi & penyimpanan histori ke MongoDB
├── .env.example               # Template konfigurasi URI MongoDB
├── requirements.txt           # Daftar dependensi Python
└── README.md                  # Dokumentasi proyek
```

## 🚀 Panduan Instalasi & Penggunaan

### 1. Prasyarat

* Python 3.10+
* MongoDB Server (Lokal atau MongoDB Atlas)

### 2. Instalasi Dependensi

```bash
git clone https://github.com/xexoxexo/Sequence-Labeling.git
cd Sequence-Labeling
pip install -r requirements.txt
```

*(Pastikan pustaka seperti `torch`, `transformers`, `pytorch-crf`, `seqeval`, `pymongo`, dan `fastapi` terpasang).*

### 3. Konfigurasi MongoDB

Salin file `.env.example` menjadi `.env` dan sesuaikan koneksi MongoDB Anda:

```env
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB_NAME=panji_event_extraction
```

### 4. Menjalankan Pipeline Data & Pelatihan

```bash
# 1. Impor korpus dan skema anotasi ke MongoDB
python scripts/mongo_loader.py --import-data data/pilot_panji.jsonl

# 2. Jalankan pelatihan & evaluasi model (atau melalui notebook di folder extraction-pnji/)
jupyter notebook extraction-pnji/
```

## 👥 Tim Peneliti & Kontributor

Capstone Project — **Program Studi Sistem Informasi, Fakultas Teknik dan Ilmu Komputer (FTIK), Universitas Nusantara PGRI Kediri** (Semester Ganjil 2026/2027).

* **Dosen Pembimbing:** Dr. Erna Daniati, S.Kom., M.Kom.
* **Kontributor:**
  * Zaky Arman Maulana ([@xexoxexo](https://github.com/xexoxexo))
  * Fahrizal Arya ([@FahrizalArya8](https://github.com/FahrizalArya8))