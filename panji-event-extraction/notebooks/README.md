# Notebook

`panji_event_extraction_walkthrough.ipynb` adalah versi mandiri (self-contained) untuk belajar dan eksperimen di
Colab. **Sumber kebenaran kode ada di `src/panji_event/`**; notebook ini tidak dipakai untuk produksi dan tidak
selalu sinkron dengan paket. Perbedaan penting: notebook memilih model terbaik berdasarkan skor *test*, sedangkan
paket (`panji-train`) memilih berdasarkan skor *dev* agar test set tidak ikut menentukan pilihan model.
