# Data

- `sample/panji_dummy_corpus.jsonl`: 240 kalimat **DUMMY** hasil templat (`panji-dummy-data`), hanya untuk uji pipeline/CI.
- Korpus asli (`panji_event_annotations.jsonl`) **tidak boleh di-commit** karena menyangkut hak cipta/izin sumber.
  Versikan dengan DVC atau object storage; catat `sha256` berkas pada dataset card
  (`panji-train` mencatatnya otomatis di `run_info.json`).
