"""Konfigurasi terpusat aplikasi."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

PRODUK_CSV = DATA_DIR / "produk_skincare.csv"
ATURAN_CSV = DATA_DIR / "aturan_kondisi_bahan.csv"

# Bobot kelas model CNN (dipakai pada Tahap 2)
KELAS_JENIS_KULIT = ["kering", "normal", "berminyak", "kombinasi"]
KELAS_JERAWAT = ["bersih", "ringan", "sedang", "berat"]

MODEL_JENIS_KULIT = MODEL_DIR / "jenis_kulit.pt"
MODEL_JERAWAT = MODEL_DIR / "jerawat.pt"
# Model landmark wajah bawaan MediaPipe (FaceLandmarker)
MODEL_LANDMARK = MODEL_DIR / "face_landmarker.task"

# ── Ambang batas heuristik ─────────────────────────────
# Nilai awal berdasarkan uji coba manual. WAJIB dikalibrasi ulang
# terhadap dataset sendiri sebelum dipakai untuk penelitian.
AMBANG = {
    "kilap_tinggi": 0.14,     # fraksi piksel specular di satu region
    "kilap_rendah": 0.04,
    "selisih_tzone": 0.05,    # selisih kilap T-zone vs pipi -> kombinasi
    "tekstur_kasar": 120.0,   # varians Laplacian
    "kemerahan_tinggi": 12.0, # rerata kanal a* (LAB)
    "lesi_ringan": 4,         # jumlah blob kemerahan
    "lesi_sedang": 12,
    "lesi_berat": 25,
}

# Resolusi minimum citra masukan agar analisis layak
MIN_LEBAR = 480
