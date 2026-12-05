# Pedoman Anotasi Event Cerita Panji, versi 0.1 (DRAF)

Draf ini diturunkan dari skema pada panduan Capstone (Bab 6) dan **harus direvisi setelah pilot annotation**
(50–100 kalimat). Setiap perubahan dicatat pada tabel versi di bawah.

## 1. Satuan anotasi
Satu kalimat per baris JSONL. Satu kalimat boleh memuat banyak event (`events` berupa list).

## 2. Event
Event = peristiwa, tindakan, atau perubahan keadaan yang melibatkan tokoh, lokasi, waktu, objek, atau pihak lain.
- **Trigger**: kata/frasa yang paling jelas mengungkap event (umumnya verba inti). Contoh: `berangkat`, `berganti nama`.
- **Trigger multi-kata** ditulis utuh dan berurutan seperti di teks (`berganti nama`).
- Satu trigger = satu event. Dua trigger berbeda dalam satu kalimat = dua event.
- Event implisit (tanpa trigger eksplisit) **tidak dianotasi** pada v0.1; tandai kalimatnya untuk analisis kesalahan.

## 3. Tipe event
| Tipe | Deskripsi | Contoh trigger |
|---|---|---|
| MOVEMENT | perpindahan tempat | pergi, berangkat, tiba |
| SEARCH | usaha mencari | mencari, menyusul |
| MEETING | pertemuan antartokoh | bertemu, menghadap |
| COMMUNICATION | penyampaian informasi | berkata, bertanya, mengutus |
| CONFLICT | pertentangan/kekerasan | menyerang, melawan |
| DISGUISE | penyamaran/perubahan identitas | menyamar, berganti nama |
| MARRIAGE_RELATION | pernikahan/pertunangan | menikah, bertunangan |
| EMOTION_STATE | kondisi emosional | rindu, sedih, marah |
| DISCOVERY | penemuan/pengenalan identitas | menemukan, mengenali |
| COMMAND_ORDER | perintah/titah | memerintah, menitahkan |

**Aturan prioritas bila ambigu** (lengkapi setelah pilot): `menghadap` → MEETING (bukan MOVEMENT).

## 4. Role argumen
| Role | Makna | Contoh |
|---|---|---|
| Agent | pelaku tindakan | Raden Panji |
| Patient | pihak yang dikenai tindakan | musuh, utusan |
| Theme | objek yang dipindahkan/dicari | Dewi Sekartaji, surat |
| Source | lokasi asal | Jenggala |
| Destination | lokasi tujuan | Kediri |
| Instrument | alat yang digunakan | kuda, pusaka |
| Time | waktu kejadian | malam hari |
| Purpose | tujuan tindakan | mencari Dewi Sekartaji |
| Recipient | penerima pesan/perintah | prajurit, raja |
| Location | tempat kejadian (tambahan; dipakai pada contoh error analysis di panduan) | hutan |

## 5. Aturan span argumen
1. `text` argumen harus **substring persis** dari kalimat (huruf besar/kecil tidak dibedakan). Anotasi yang tidak
   ditemukan di teks akan tercatat sebagai warning konversi.
2. Ambil frasa terpanjang yang masih menjadi satu konstituen (`Raden Panji`, bukan `Panji`), tanpa tanda baca di
   ujungnya.
3. Argumen **tidak boleh menimpa trigger** event yang sama. Argumen boleh memuat trigger event *lain*
   (`Purpose` = "mencari Dewi Sekartaji" pada event `berangkat`).
4. Argumen untuk event berbeda dianotasi **terpisah per event**; entitas yang sama boleh muncul di banyak event.
5. Pronomina ("ia", "beliau", "sang pangeran") dianotasi sebagai teks permukaan apa adanya; penautan ke tokoh
   (coreference) belum didukung pada v0.1.
6. Bila frasa muncul lebih dari sekali, konversi memilih kemunculan terdekat dengan trigger; beri `doc_id`
   dan susun kalimat agar tidak ambigu.

## 6. Normalisasi
Simpan teks asli/transliterasi apa adanya di `text`. Normalisasi ejaan (mis. `tjari` → `cari`) dilakukan
**opsional di tahap pemodelan** lewat `data.spelling_map_path`, supaya informasi filologis tidak hilang.

## 7. Kontrol kualitas
- Double annotation pada sebagian data; ukur dengan `panji_event.metrics.iaa_report` (kappa trigger dan F1 event).
- Selisih label diputuskan lewat adjudication; catat keputusan di bagian versi.
- Tetapkan ambang kesepakatan yang dapat diterima tim sebelum anotasi penuh.

## 8. Riwayat versi
| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | (isi) | Draf awal dari skema panduan Capstone |
