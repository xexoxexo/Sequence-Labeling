# Roadmap & Jobdesk — Sequence Labeling Cerita Panji (Judul 4 · MongoDB + Google Colab)

## 🚀 Fase 1: Import Dataset ke MongoDB & Persiapan Data Sequence Labeling (Minggu 1)
1. **Import / Auto-Upgrade 2.000 Data ke MongoDB (`panji_event_db.annotated_events`):**
   - Jalankan `python generate_dataset_2000.py` (atau `python seed_mongodb.py --uri "mongodb+srv://..." --seed`), **atau** langsung jalankan `Panji_Event_Extraction_Sequence_Labeling.ipynb` di Google Colab yang sudah punya fitur **auto-upgrade otomatis ke 2.000 kalimat kaya multi-event (~3.440 event)**.
2. **Jalankan Skrip Persiapan Dataset di Google Colab:**
   - Buka `Panji_Event_Extraction_Sequence_Labeling.ipynb` atau jalankan `colab_prepare_sequence_labeling_mongodb.py` di Google Colab dengan `MONGO_URI` tersimpan di *Colab Secrets*.
   - Verifikasi hasil **Stratified Split** (**1.400 Train / 300 Validation / 300 Test**) berdasarkan `event_type`, konversi BIO Task 1 & Task 2 (`[TRG] ... [/TRG]`), dan **Subword Alignment** menggunakan `indolem/indobert-base-uncased` (`-100` pada `[CLS]`, `[SEP]`, `[PAD]`, serta subtoken `##...`).
   - Pastikan hasil tersimpan di MongoDB (`panji_event_db.dataset_splits`) dan tercadangkan ke Google Drive dalam format `.jsonl`.
3. **Validasi Kualitas & IAA:**
   - Lakukan review manual / *double annotation* pada sampel 50–100 kalimat untuk pelaporan Cohen's Kappa di Bab 3–4.

## 📊 Fase 2: Eksperimen Model Sequence Labeling & Ablasi (Minggu 2)
1. **Pelatihan Model dari `panji_event_db.dataset_splits`:**
   - Jalankan eksperimen penuh di notebook: **CRF (baseline klasik)**, **BiLSTM-CRF (baseline neural)**, **IndoBERT (`indolem/indobert-base-uncased`) + Softmax**, **IndoBERT + CRF**, dan **XLM-R + Softmax**.
2. **Ablation Study:**
   - Bandingkan performa Task 2 **dengan** vs **tanpa** penanda `[TRG]` dan `[/TRG]`, serta manfaat layer CRF di atas IndoBERT.

## 🔍 Fase 3: Evaluasi Span-Level, Confusion Matrix & Error Analysis (Minggu 3)
1. **Evaluasi Metrik Lengkap:**
   - Laporkan Trigger ID/Cls F1, Argument ID/Role F1, **E2E Event F1**, dan **Confusion Matrix** pada test set (300 kalimat, `support` Trigger Detection ~515 event).
2. **Error Analysis:**
   - Ekstrak tabel kesalahan otomatis pada test set dan kelompokkan penyebab error (batas span, multi-event, coreference, variasi nama tokoh).

## 📝 Fase 4: Simpan Artefak Model, Demo & Laporan Akhir (Minggu 4)
1. **Simpan & Uji Muat Ulang Model:**
   - Jalankan `save_artifacts()` dan `load_artifacts()` ke Google Drive agar model siap dibungkus ke API FastAPI / aplikasi demo web.
2. **Dokumentasi Laporan Capstone:**
   - Pindahkan tabel distribusi stratified, hasil alignment subword, perbandingan model, confusion matrix, dan contoh output JSON ke laporan akhir.
