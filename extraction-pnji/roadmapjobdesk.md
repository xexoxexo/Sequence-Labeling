🚀 Fase 1: Migrasi Data Riil & Validasi (Minggu 1)
Unggah Data Riil: Ganti data dummy dengan mengunggah berkas anotasi asli tim Anda sebagai panji_event_annotations.jsonl di panel kiri Colab.
Pengujian Kesepakatan Anotator (IAA):
Tugas: Jalankan fungsi pengukur kesepakatan annotator pada data sampel yang dianotasi ganda.
Pertanyaan Reflektif: Jika nilai Cohen's Kappa yang Anda dapatkan di bawah 0.70, tindakan apa yang sebaiknya Anda dan tim lakukan terhadap pedoman anotasi (annotation guidelines) Anda?
Validasi Warning Pemrosesan: Jalankan sel konversi data untuk memastikan tidak ada kesalahan koordinat/teks (warning konversi bernilai 0).


📊 Fase 2: Eksperimen Model & Tuning (Minggu 2)
Pelatihan Model Baseline vs Transformer: Jalankan pengujian penuh untuk model CRF (baseline), IndoBERT (Softmax & CRF), dan XLM-R.
Ablasi Fitur (Ablation Study): Uji model IndoBERT tanpa menggunakan penanda khusus [TRG] dan [/TRG], lalu uji efek normalisasi ejaan dengan mengisi kamus penyesuaian ejaan.
Pertanyaan Reflektif: Mengapa perbandingan dengan baseline klasik (CRF) sangat krusial dicantumkan di Bab 4 skripsi Anda meskipun skor transformer diperkirakan jauh lebih tinggi?


🔍 Fase 3: Analisis Kesalahan (Error Analysis) & Interpretasi (Minggu 3)
Evaluasi End-to-End: Analisis metrik ketat E2E Event F1 pada data uji.
Identifikasi Pola Kegagalan: Ekstrak tabel kesalahan otomatis menggunakan fungsi analisis kesalahan yang ada di akhir modul.
Pertanyaan Reflektif: Dari prediksi salah yang muncul, bagaimana Anda mengelompokkan kesalahan yang murni disebabkan oleh batasan tokenisasi versus kesalahan yang disebabkan oleh ambiguitas konteks kalimat Panji?


📝 Fase 4: Integrasi Sistem & Penyusunan Laporan (Minggu 4)
Penyimpanan Artefak: Amankan bobot model terbaik beserta konfigurasinya.
Dokumentasi Bab 4 & 5: Pindahkan hasil visualisasi distribusi data, tabel perbandingan eksperimen, dan contoh prediksi sukses/gagal ke draf laporan Anda.