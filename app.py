"""
Aplikasi Streamlit — Deteksi Kondisi Kulit Wajah & Rekomendasi Skincare.

Jalankan:  streamlit run app.py
"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.face_analysis import analisis_wajah
from src.recommender import rekomendasikan

st.set_page_config(page_title="Analisis Kulit Wajah", page_icon="🧴", layout="wide")

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Tentang")
    st.write(
        "Prototipe akademik: menganalisis citra wajah untuk memperkirakan "
        "jenis kulit dan tingkat jerawat, lalu menyusun rutinitas skincare "
        "berbasis aturan bahan aktif."
    )
    st.divider()
    st.subheader("Pengaturan")
    maks_produk = st.slider("Produk per langkah rutinitas", 1, 3, 2)
    tampil_teknis = st.checkbox("Tampilkan fitur teknis per region", value=False)
    st.divider()
    st.caption(
        "Hasil bersifat saran kosmetik, **bukan diagnosis medis**. "
        "Untuk keluhan kulit yang menetap, konsultasikan ke dokter "
        "spesialis dermatologi."
    )

st.title("🧴 Analisis Kulit Wajah & Rekomendasi Skincare")

# ── Masukan ────────────────────────────────────────────────────────────
tab_unggah, tab_kamera = st.tabs(["📁 Unggah foto", "📷 Ambil dari kamera"])
berkas = None
with tab_unggah:
    berkas = st.file_uploader(
        "Foto wajah menghadap depan, pencahayaan merata, tanpa riasan",
        type=["jpg", "jpeg", "png"],
    )
with tab_kamera:
    kamera = st.camera_input("Ambil foto")
    if kamera is not None:
        berkas = kamera

if berkas is None:
    st.info(
        "Unggah atau ambil foto untuk memulai.\n\n"
        "**Syarat foto yang baik:** lebar minimal 480 piksel · wajah tidak "
        "tertutup rambut atau masker · hindari lampu berwarna · jangan pakai "
        "filter kecantikan (filter akan menghapus tekstur yang justru dianalisis)."
    )
    st.stop()

# ── Analisis ───────────────────────────────────────────────────────────
data = np.frombuffer(berkas.getvalue(), np.uint8)
bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

with st.spinner("Mendeteksi wajah dan menganalisis region kulit…"):
    hasil = analisis_wajah(bgr)

if not hasil.berhasil:
    st.error(hasil.pesan)
    st.stop()

# ── Hasil analisis ─────────────────────────────────────────────────────
kiri, kanan = st.columns([1, 1.3])

with kiri:
    st.subheader("Peta region wajah")
    st.image(
        cv2.cvtColor(hasil.overlay, cv2.COLOR_BGR2RGB),
        caption="Garis warna = region analisis · lingkaran merah = dugaan lesi",
        use_container_width=True,
    )

with kanan:
    st.subheader("Hasil analisis")
    m1, m2, m3 = st.columns(3)
    m1.metric("Jenis kulit", hasil.jenis_kulit.capitalize(),
              f"keyakinan {hasil.kepercayaan_jenis_kulit:.0%}")
    m2.metric("Tingkat jerawat", hasil.tingkat_jerawat.capitalize())
    m3.metric("Dugaan lesi", hasil.total_lesi)

    st.caption(f"Metode: **{hasil.metode}** · kemerahan rerata (a\\*): "
               f"{hasil.kemerahan_rerata:+.1f}")

    # Perbandingan kilap T-zone vs pipi — dasar klasifikasi jenis kulit
    kilap = pd.DataFrame({
        "Region": ["Dahi", "Hidung", "Pipi kiri", "Pipi kanan", "Dagu"],
        "Kilap": [hasil.regions[k].kilap for k in
                  ["dahi", "hidung", "pipi_kiri", "pipi_kanan", "dagu"]],
    }).set_index("Region")
    st.bar_chart(kilap, height=200)
    st.caption("Kilap tinggi di T-zone namun rendah di pipi menandakan kulit kombinasi.")

if tampil_teknis:
    with st.expander("Fitur teknis per region"):
        st.dataframe(
            pd.DataFrame([
                {"Region": r.nama, "Kilap": r.kilap, "Tekstur (var Laplacian)": r.tekstur,
                 "Kemerahan (a*)": r.kemerahan, "Lesi": r.jumlah_lesi,
                 "Luas (px)": r.luas_piksel}
                for r in hasil.regions.values()
            ]),
            hide_index=True, use_container_width=True,
        )

st.divider()

# ── Rekomendasi ────────────────────────────────────────────────────────
rek = rekomendasikan(hasil, maks_per_langkah=maks_produk)

st.subheader("Rekomendasi rutinitas")
st.write("Kondisi terdeteksi: " + " · ".join(f"`{k}`" for k in rek.kondisi_terdeteksi))

for p in rek.peringatan:
    st.warning(p)

pagi = rek.produk[rek.produk["waktu_pakai"].str.contains("pagi")]
malam = rek.produk[rek.produk["waktu_pakai"].str.contains("malam")]

kol_pagi, kol_malam = st.columns(2)
for kol, judul, tabel in ((kol_pagi, "☀️ Rutinitas pagi", pagi),
                          (kol_malam, "🌙 Rutinitas malam", malam)):
    with kol:
        st.markdown(f"### {judul}")
        if tabel.empty:
            st.caption("Tidak ada produk terpilih.")
            continue
        for langkah, grup in tabel.groupby("langkah"):
            st.markdown(f"**{int(langkah)}. {grup['nama_langkah'].iloc[0]}**")
            for _, b in grup.iterrows():
                bahan = b["bahan_aktif"] if b["bahan_aktif"] != "-" else "tanpa bahan aktif"
                st.markdown(f"- {b['nama_kategori_produk']} — *{bahan}* ({b['kadar']})")
                if isinstance(b["catatan"], str) and b["catatan"].strip():
                    st.caption(f"  ↳ {b['catatan']}")

with st.expander("Mengapa bahan-bahan ini?"):
    st.dataframe(
        rek.bahan_disarankan.rename(columns={
            "bahan_aktif": "Bahan aktif", "prioritas": "Prioritas", "alasan": "Alasan"}),
        hide_index=True, use_container_width=True,
    )
    if rek.bahan_dihindari:
        st.markdown("**Sebaiknya dihindari:** " +
                    ", ".join(f"`{x}`" for x in rek.bahan_dihindari))
    if rek.kontraindikasi:
        st.markdown("**Kontraindikasi / perhatian khusus:** " +
                    ", ".join(f"`{x}`" for x in rek.kontraindikasi))

st.divider()
st.caption(
    "⚠️ Prototipe penelitian. Mode heuristik belum tervalidasi secara klinis "
    "dan dapat keliru, terutama pada pencahayaan tidak ideal atau warna kulit "
    "yang kurang terwakili dalam kalibrasi. Jangan dijadikan dasar pengobatan."
)
