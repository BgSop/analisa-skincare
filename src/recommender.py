"""
Mesin rekomendasi berbasis aturan (rule engine).

Dipisah dari model agar hasil dapat dijelaskan: setiap produk yang muncul
selalu bisa ditelusuri ke kondisi apa dan bahan aktif apa yang memicunya.
Inilah alasan pendekatan hybrid dipilih, bukan CNN end-to-end ke produk.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import PRODUK_CSV, ATURAN_CSV
from .face_analysis import HasilAnalisis

URUTAN_LANGKAH = {
    1: "Pembersih", 2: "Toner", 3: "Serum",
    4: "Treatment", 5: "Pelembap", 6: "Tabir surya",
}


@dataclass
class Rekomendasi:
    produk: pd.DataFrame        # produk terpilih, terurut per langkah
    bahan_disarankan: pd.DataFrame
    bahan_dihindari: list[str]
    kontraindikasi: list[str]
    kondisi_terdeteksi: list[str]
    peringatan: list[str]


def _muat(path, nama):
    try:
        return pd.read_csv(path)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Berkas {nama} tidak ditemukan di {path}. "
            "Jalankan aplikasi dari folder proyek."
        ) from e


def _cocok(kolom_multi: str, nilai: str) -> bool:
    """Kolom bergaya 'a|b|c' dicek apakah memuat nilai."""
    if pd.isna(kolom_multi) or kolom_multi == "-":
        return True
    return nilai in [x.strip() for x in str(kolom_multi).split("|")]


def susun_kondisi(hasil: HasilAnalisis) -> list[str]:
    """Terjemahkan hasil analisis jadi daftar kondisi untuk rule engine."""
    kondisi = [hasil.jenis_kulit]
    if hasil.tingkat_jerawat != "bersih":
        kondisi.append("jerawat")
    # Komedo diperkirakan dari kilap T-zone tinggi + lesi di hidung/dahi
    lesi_tzone = sum(
        hasil.regions[r].jumlah_lesi for r in ("hidung", "dahi") if r in hasil.regions
    )
    if lesi_tzone >= 3 and hasil.jenis_kulit in ("berminyak", "kombinasi"):
        kondisi.append("komedo")
    if hasil.kemerahan_rerata >= 12.0:
        kondisi.append("kemerahan")
    return kondisi


def rekomendasikan(hasil: HasilAnalisis, maks_per_langkah: int = 2) -> Rekomendasi:
    if not hasil.berhasil:
        raise ValueError("Analisis wajah gagal; tidak ada dasar untuk rekomendasi.")

    produk = _muat(PRODUK_CSV, "basis data produk")
    aturan = _muat(ATURAN_CSV, "basis aturan")

    kondisi = susun_kondisi(hasil)
    peringatan: list[str] = []

    # ── 1. Pilih aturan yang relevan ───────────────────────────────────
    rel = aturan[
        aturan["kondisi"].isin(kondisi + ["semua"])
        & (
            (aturan["tingkat"] == "-")
            | (aturan["tingkat"] == hasil.tingkat_jerawat)
        )
    ].copy()

    if "rujuk_dokter" in rel["bahan_aktif"].values:
        peringatan.append(
            "Tingkat jerawat terbaca **berat**. Kondisi ini memerlukan "
            "penanganan dokter spesialis kulit. Rekomendasi di bawah hanya "
            "perawatan pendukung, bukan pengganti terapi medis."
        )
        rel = rel[rel["bahan_aktif"] != "rujuk_dokter"]

    bahan = (
        rel.groupby("bahan_aktif", as_index=False)
        .agg(prioritas=("prioritas", "min"), alasan=("alasan", "first"))
        .sort_values("prioritas")
    )
    daftar_bahan = bahan["bahan_aktif"].tolist()

    def _kumpul(kolom: str) -> list[str]:
        return sorted({
            x.strip()
            for v in rel[kolom].dropna()
            for x in str(v).split("|")
            if x.strip() and x.strip() != "-"
        })

    dihindari = _kumpul("hindari")
    kontra = _kumpul("kontraindikasi")

    # ── 2. Saring produk ───────────────────────────────────────────────
    def skor(baris) -> float:
        if not _cocok(baris["cocok_jenis_kulit"], hasil.jenis_kulit):
            return -1.0
        s = 1.0
        bahan_produk = [b.strip() for b in str(baris["bahan_aktif"]).split("|")]
        cocok_bahan = [b for b in bahan_produk if b in daftar_bahan]
        s += 2.0 * len(cocok_bahan)
        if any(_cocok(baris["cocok_kondisi"], k) and baris["cocok_kondisi"] != "-"
               for k in kondisi):
            s += 1.5
        # Produk tanpa bahan aktif (pembersih/pelembap dasar) tetap diperlukan
        if baris["kategori"] in ("pembersih", "pelembap", "tabir_surya"):
            s += 0.5
        return s

    produk["skor"] = produk.apply(skor, axis=1)
    terpilih = produk[produk["skor"] > 0].copy()

    # Ambil N teratas per langkah rutinitas
    terpilih = (
        terpilih.sort_values(["langkah", "skor"], ascending=[True, False])
        .groupby("langkah", group_keys=False)
        .head(maks_per_langkah)
        .reset_index(drop=True)
    )
    terpilih["nama_langkah"] = terpilih["langkah"].map(URUTAN_LANGKAH)

    # ── 3. Peringatan keamanan kombinasi ───────────────────────────────
    aktif = set()
    for v in terpilih["bahan_aktif"]:
        aktif.update(b.strip() for b in str(v).split("|"))
    if {"benzoyl peroxide", "adapalene"} <= aktif or {"benzoyl peroxide", "retinol"} <= aktif:
        peringatan.append(
            "Benzoyl peroxide dan retinoid (adapalene/retinol) sebaiknya "
            "tidak dipakai bersamaan dalam satu waktu — selang-seling malam."
        )
    if {"ascorbic acid", "salicylic acid"} <= aktif:
        peringatan.append(
            "Vitamin C dan BHA pada waktu bersamaan berisiko iritasi. "
            "Pakai vitamin C pagi, BHA malam."
        )
    if hasil.kepercayaan_jenis_kulit < 0.5:
        peringatan.append(
            "Kepercayaan klasifikasi jenis kulit rendah. Ambil foto ulang "
            "dengan pencahayaan merata dan wajah bebas riasan."
        )

    return Rekomendasi(
        produk=terpilih,
        bahan_disarankan=bahan,
        bahan_dihindari=dihindari,
        kontraindikasi=kontra,
        kondisi_terdeteksi=kondisi,
        peringatan=peringatan,
    )
