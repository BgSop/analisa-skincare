# Deteksi Kondisi Kulit Wajah & Rekomendasi Skincare

Prototipe aplikasi desktop (Streamlit) yang menganalisis citra wajah untuk
memperkirakan **jenis kulit** dan **tingkat jerawat**, lalu menyusun rutinitas
skincare berbasis aturan bahan aktif.

Disusun sebagai bahan ajar: dapat dijalankan sejak hari pertama dengan mode
heuristik (tanpa model terlatih), lalu ditingkatkan bertahap ke CNN.

---

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

---

## Struktur

```
skincare-app/
├── app.py                        Antarmuka Streamlit
├── requirements.txt
├── src/
│   ├── config.py                 Jalur berkas, daftar kelas, ambang batas
│   ├── face_analysis.py          Landmark, segmentasi region, ekstraksi fitur
│   ├── recommender.py            Mesin aturan kondisi → bahan aktif → produk
│   └── model.py                  Pelatihan CNN (Tahap 2, opsional)
├── data/
│   ├── produk_skincare.csv       Basis data produk
│   └── aturan_kondisi_bahan.csv  Basis aturan
└── models/                       Bobot model hasil pelatihan
```

---

## Cara kerja

```
Foto  →  MediaPipe FaceMesh (468 landmark)
      →  Segmentasi 5 region: dahi, hidung, pipi kiri, pipi kanan, dagu
      →  Normalisasi pencahayaan (CLAHE pada kanal L)
      →  Fitur per region:
             kilap       fraksi piksel specular (V tinggi, S rendah, kontras lokal)
             tekstur     varians Laplacian
             kemerahan   rerata kanal a* (LAB)
             lesi        blob kemerahan lokal yang membulat
      →  Jenis kulit: aturan perbandingan kilap T-zone vs pipi
      →  Tingkat jerawat: ambang jumlah lesi
      →  Mesin aturan: kondisi → bahan aktif → saring produk → rutinitas pagi/malam
```

**Pendekatan hybrid, bukan CNN end-to-end ke produk.** Alasannya dua: data
pasangan "foto wajah → produk yang terbukti cocok" tidak tersedia, dan hasil
CNN langsung ke produk tidak bisa dijelaskan ke pengguna. Dengan mesin aturan,
setiap rekomendasi selalu dapat ditelusuri ke kondisi dan bahan aktif pemicunya.

---

## Peta jalan pengembangan

**Tahap 1 — Heuristik (sudah jalan).** Semua kode di atas berfungsi tanpa
dataset. Cocok untuk mendemonstrasikan pipeline computer vision ke mahasiswa:
ruang warna, morfologi, segmentasi berbasis landmark.

**Tahap 2 — CNN.** Siapkan dataset berformat ImageFolder:

```
data/dataset/jenis_kulit/{train,val}/{kering,normal,berminyak,kombinasi}/
data/dataset/jerawat/{train,val}/{bersih,ringan,sedang,berat}/
```

Lepas komentar `torch`/`torchvision`/`scikit-learn` pada `requirements.txt`, lalu:

```bash
python -m src.model --tugas jenis_kulit --epoch 20
python -m src.model --tugas jerawat --epoch 30
```

Model tersimpan ke `models/`. Arsitektur: MobileNetV3-Small (inferensi di
bawah 1 detik pada CPU). Bobot kelas otomatis dihitung karena grade berat
selalu minoritas.

**Tahap 3 — Validasi.** Bandingkan prediksi model dengan penilaian manual pada
set uji yang dipisah sejak awal. Laporkan accuracy, macro-F1, dan confusion
matrix per kelas — bukan accuracy tunggal, karena data tidak seimbang.

---

## Dataset publik

| Dataset | Isi | Catatan |
|---|---|---|
| **ACNE04** | Citra wajah dengan grade keparahan jerawat (skala Hayashi) + kotak lesi | Tolok ukur de facto untuk penilaian jerawat tingkat citra. Rilis kanonik berisi 1.457 citra dan 18.983 kotak lesi, terbagi empat grade. Subset resolusi 1024 tambahan membawa totalnya ke sekitar 2.983 citra |
| **ACNE04-v2** | Pelabelan ulang ACNE04 oleh pakar | 1.204 citra dengan 32.443 anotasi; citra kualitas rendah dibuang. Tersedia di `github.com/AIpourlapeau/acne04v2` |
| **Multi-Class Skin Disease with Severity Levels** | Jerawat dan eksim dalam tiga tingkat keparahan, plus kulit normal | Mendeley Data, DOI `10.17632/6sjcrtg54p.3`. Sudah tersusun per direktori kelas, langsung kompatibel dengan ImageFolder |
| **Roboflow Universe — skin type** | Klasifikasi normal / kering / berminyak / kombinasi | Beberapa proyek publik berlisensi CC BY 4.0. Kualitas pelabelan bervariasi, perlu audit manual |

**Peringatan penting tentang keterwakilan.** ACNE04 terdiri dari citra wajah
Tionghoa. Dataset jenis kulit publik umumnya didominasi kulit terang. Model
yang dilatih hanya dengan data ini akan salah membaca kemerahan dan noda pada
kulit lebih gelap. Untuk penggunaan di Indonesia, tambahkan data lokal dan
laporkan kinerja terpisah per kelompok warna kulit (skala Fitzpatrick). Ini
sekaligus bahan diskusi etika AI yang baik untuk kelas.

Ukuran dataset rujukan: sekitar 1.000–3.000 citra per tugas sudah cukup untuk
transfer learning dengan MobileNetV3 atau EfficientNet-B0.

---

## Yang perlu dilengkapi

1. **Basis data produk** (`data/produk_skincare.csv`) berisi 17 baris contoh
   pada tingkat kategori, bukan merek. Kolom `contoh_di_pasaran` sengaja
   dikosongkan — isi dengan produk nyata dan verifikasi daftar bahannya pada
   kemasan atau situs resmi, jangan dari ingatan.
2. **Basis aturan** (`data/aturan_kondisi_bahan.csv`) disusun dari panduan
   skincare umum. Sebelum dipakai di luar kelas, mintalah apoteker atau dokter
   spesialis kulit memverifikasi pemetaan kondisi → bahan aktif, kadar, dan
   kontraindikasinya.
3. **Kalibrasi ambang batas** pada `src/config.py` (kamus `AMBANG`) ditetapkan
   dari uji coba manual, bukan dari data. Kalibrasi ulang terhadap dataset
   sendiri sebelum melaporkan angka apa pun dalam tulisan ilmiah.

---

## Batasan

Aplikasi ini memperkirakan kondisi kosmetik kulit, **bukan mendiagnosis
penyakit**. Dermatitis, rosacea, melasma, dan lesi yang mencurigakan berada di
ranah dokter. Mode heuristik belum tervalidasi secara klinis dan dapat keliru,
terutama pada pencahayaan tidak merata, wajah berias, atau warna kulit yang
kurang terwakili dalam kalibrasi. Disclaimer ini sudah ditampilkan di
antarmuka dan sebaiknya tidak dihapus.
