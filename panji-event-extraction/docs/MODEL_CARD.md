# Model Card: panji-event (DRAF; belum ada model terlatih pada data nyata)

> Angka evaluasi sengaja **dikosongkan**. Satu-satunya hasil yang pernah dijalankan memakai data dummy dan model mini
> berbobot acak (hanya untuk menguji kode), sehingga tidak boleh dikutip sebagai performa.

## Ringkasan
Dua tagger berurutan: (1) trigger + tipe event, (2) role argumen dikondisikan pada trigger (`[TRG]…[/TRG]`).
Varian: CRF (baseline), IndoBERT/XLM-R dengan head softmax atau CRF.

| Bidang | Isi |
|---|---|
| Versi model / run | (isi `run_info.json`) |
| Arsitektur | (mis. `indobenchmark/indobert-base-p1` + CRF) |
| Data latih | Lihat `DATASET_CARD.md` (versi, hash) |
| Hyperparameter | (dari `run_info.json`) |
| Seed / lingkungan | (dari `run_info.json`) |

## Penggunaan yang dimaksud
Riset dan alat bantu analisis teks Panji (digital humanities): memetakan perjalanan tokoh, pola pencarian, konflik,
dan basis data peristiwa. Keluaran perlu **ditinjau manusia** (ada fitur koreksi manual pada rancangan demo).

## Di luar cakupan
- Teks di luar domain cerita Panji (berita, media sosial) tanpa evaluasi ulang.
- Keputusan otomatis tanpa tinjauan pakar naskah/filologi.
- Pemahaman antar-kalimat, coreference, dan event implisit.

## Evaluasi (isi setelah ada hasil nyata; laporkan test set sekali)
| Metrik | CRF | IndoBERT+Softmax | IndoBERT+CRF | XLM-R+Softmax |
|---|---|---|---|---|
| Trigger ID / Cls F1 | TBD | TBD | TBD | TBD |
| Arg ID / Role F1 (trigger gold) | TBD | TBD | TBD | TBD |
| E2E Event F1 (strict) | TBD | TBD | TBD | TBD |

Sertakan juga: ukuran test set, interval kepercayaan/varians antar-seed, ablasi (trigger marker, normalisasi ejaan,
CRF vs softmax), dan ringkasan error analysis.

## Keterbatasan yang diketahui
Lihat bagian "Batasan yang diketahui" pada `README.md`. Tambahkan temuan dari error analysis korpus nyata.

## Pertimbangan etika & budaya
Teks Panji adalah warisan budaya. Pastikan atribusi sumber, izin penggunaan naskah/terjemahan, dan hindari
menyajikan keluaran model sebagai tafsir otoritatif.

## Operasional
- Artefak: `best_model/` dengan `manifest.json` (SHA-256). Muat hanya dari sumber tepercaya (CRF memakai pickle).
- Layanan: `panji_event.serving.api`; tanpa autentikasi/rate limit bawaan.
- Pemilik & kontak, jadwal evaluasi ulang, kriteria rollback: (isi)
