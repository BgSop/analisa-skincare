"""
Analisis visual wajah.

Alur:
  1. Deteksi wajah + 468 landmark (MediaPipe FaceMesh)
  2. Potong region: dahi, hidung, pipi kiri, pipi kanan, dagu
  3. Normalisasi pencahayaan (CLAHE pada kanal L)
  4. Ekstraksi fitur per region: kilap, tekstur, kemerahan, jumlah lesi
  5. Simpulkan jenis kulit + tingkat jerawat (heuristik, bisa diganti CNN)
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np

from .config import AMBANG, MIN_LEBAR, MODEL_LANDMARK

# ── Indeks landmark MediaPipe FaceMesh per region ──────────────────────
# Setiap region didefinisikan sebagai poligon tertutup dari indeks landmark.
REGION_LANDMARK = {
    "dahi":       [10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
                   361, 288, 397, 365, 379, 378, 400, 377, 152],  # dipangkas di bawah
    "hidung":     [168, 193, 245, 128, 114, 217, 198, 209, 49, 64,
                   98, 97, 2, 326, 327, 294, 279, 429, 420, 437,
                   343, 357, 465, 417],
    "pipi_kiri":  [116, 117, 118, 119, 120, 121, 128, 126, 142, 36,
                   205, 206, 207, 187, 123, 116],
    "pipi_kanan": [345, 346, 347, 348, 349, 350, 357, 355, 371, 266,
                   425, 426, 427, 411, 352, 345],
    "dagu":       [202, 204, 194, 201, 200, 421, 418, 424, 422, 432,
                   430, 394, 395, 369, 396, 175, 171, 140, 170, 169,
                   210, 202],
}

# Dahi perlu definisi khusus: landmark FaceMesh berhenti di garis alis,
# jadi region dahi diperluas ke atas secara proporsional.
DAHI_ALIS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]

TZONE = ("dahi", "hidung")
PIPI = ("pipi_kiri", "pipi_kanan")


@dataclass
class FiturRegion:
    """Fitur numerik satu region wajah."""
    nama: str
    kilap: float = 0.0          # fraksi piksel specular (0-1)
    tekstur: float = 0.0        # varians Laplacian
    kemerahan: float = 0.0      # rerata kanal a* LAB (dinormalisasi)
    jumlah_lesi: int = 0        # blob kemerahan terdeteksi
    luas_piksel: int = 0


@dataclass
class HasilAnalisis:
    """Keluaran lengkap analisis satu citra wajah."""
    berhasil: bool
    pesan: str = ""
    jenis_kulit: str = ""
    kepercayaan_jenis_kulit: float = 0.0
    tingkat_jerawat: str = ""
    total_lesi: int = 0
    kemerahan_rerata: float = 0.0
    regions: dict[str, FiturRegion] = field(default_factory=dict)
    overlay: Optional[np.ndarray] = None   # citra dengan region tergambar
    metode: str = "heuristik"              # "heuristik" | "cnn"

    def ringkas(self) -> dict:
        return {
            "jenis_kulit": self.jenis_kulit,
            "tingkat_jerawat": self.tingkat_jerawat,
            "total_lesi": self.total_lesi,
            "kemerahan_rerata": round(self.kemerahan_rerata, 2),
            "metode": self.metode,
            "regions": {k: asdict(v) for k, v in self.regions.items()},
        }


# ── Utilitas ───────────────────────────────────────────────────────────

def _deteksi_landmark(bgr: np.ndarray):
    """Kembalikan landmark wajah pertama, atau None bila tidak ada wajah.

    MediaPipe diimpor malas (lazy) agar impor modul tetap ringan.
    Indeks 0-467 FaceLandmarker sama dengan FaceMesh lama.
    """
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not MODEL_LANDMARK.exists():
        raise FileNotFoundError(
            f"Model landmark tidak ditemukan: {MODEL_LANDMARK}. Unduh dari "
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task"
        )

    opsi = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL_LANDMARK.read_bytes()),
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    citra = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
    )
    with vision.FaceLandmarker.create_from_options(opsi) as detektor:
        hasil = detektor.detect(citra)
    return hasil.face_landmarks[0] if hasil.face_landmarks else None


def normalisasi_pencahayaan(bgr: np.ndarray) -> np.ndarray:
    """CLAHE pada kanal L (LAB) — meratakan pencahayaan tanpa merusak warna.

    Langkah ini penting: tanpanya, foto yang diambil di bawah lampu kuning
    akan terbaca sebagai 'kemerahan tinggi' secara keliru.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _poligon_region(landmarks, idx_list, w: int, h: int) -> np.ndarray:
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idx_list]
    return np.array(pts, dtype=np.int32)


def _poligon_dahi(landmarks, w: int, h: int) -> np.ndarray:
    """Region dahi: garis alis diperluas ke atas sebesar 55% tinggi wajah atas."""
    alis = [(landmarks[i].x * w, landmarks[i].y * h) for i in DAHI_ALIS]
    alis.sort(key=lambda p: p[0])
    y_alis = float(np.mean([p[1] for p in alis]))
    y_atas = max(0.0, y_alis - 0.55 * (y_alis - landmarks[10].y * h) - 0.10 * h)
    bawah = [(int(x), int(y)) for x, y in alis]
    atas = [(int(x), int(y_atas)) for x, _ in reversed(alis)]
    return np.array(bawah + atas, dtype=np.int32)


def _masker_region(landmarks, w: int, h: int) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for nama in ("hidung", "pipi_kiri", "pipi_kanan", "dagu"):
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(_poligon_region(landmarks, REGION_LANDMARK[nama], w, h)), 255)
        masks[nama] = m
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(_poligon_dahi(landmarks, w, h)), 255)
    masks["dahi"] = m
    return masks


# ── Ekstraksi fitur ────────────────────────────────────────────────────

def _fitur_kilap(bgr: np.ndarray, mask: np.ndarray) -> float:
    """Fraksi piksel specular: V tinggi + S rendah pada HSV.

    Kulit berminyak memantulkan cahaya -> titik terang nyaris tak berwarna.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0
    # Ambang adaptif: persentil 85 dari V di dalam region
    v_region = v[mask > 0]
    if v_region.size == 0:
        return 0.0
    med = float(np.median(v_region))
    # Piksel specular harus menonjol terhadap kulit di sekitarnya, bukan
    # sekadar terang. Tanpa syarat kontras ini, foto yang rata-rata terang
    # akan terbaca 100% berminyak.
    v_amb = max(float(np.percentile(v_region, 92)), med + 18.0, 170.0)
    specular = (v >= v_amb) & (s <= 60) & (mask > 0)
    return float(np.count_nonzero(specular)) / area


def _fitur_tekstur(bgr: np.ndarray, mask: np.ndarray) -> float:
    """Varians Laplacian pada area region — proksi kekasaran tekstur."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    vals = lap[mask > 0]
    return float(np.var(vals)) if vals.size else 0.0


def _fitur_kemerahan(bgr: np.ndarray, mask: np.ndarray) -> float:
    """Rerata kanal a* (LAB) relatif terhadap titik netral 128."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    vals = a[mask > 0]
    return float(np.mean(vals) - 128.0) if vals.size else 0.0


def _deteksi_lesi(bgr: np.ndarray, mask: np.ndarray) -> tuple[int, list]:
    """Deteksi blob kemerahan lokal sebagai proksi lesi jerawat.

    CATATAN PENTING: ini BUKAN deteksi jerawat yang tervalidasi klinis.
    Metode ini hanya menandai area yang lebih merah dari sekitarnya.
    Untuk hasil layak publikasi, ganti dengan detektor terlatih
    (lihat src/model.py dan dataset ACNE04).
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    # Selisih terhadap rerata lokal: menyorot kemerahan yang terlokalisasi
    latar = cv2.GaussianBlur(a, (0, 0), sigmaX=15)
    selisih = cv2.GaussianBlur(a - latar, (0, 0), sigmaX=2)
    selisih[mask == 0] = 0
    norm = cv2.normalize(selisih, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, biner = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    biner = cv2.morphologyEx(biner, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    kontur, _ = cv2.findContours(biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    luas_region = max(int(np.count_nonzero(mask)), 1)
    lesi = []
    for c in kontur:
        luas = cv2.contourArea(c)
        # Saring berdasarkan proporsi luas region, bukan piksel absolut,
        # agar tidak tergantung resolusi citra.
        if not (0.00008 * luas_region < luas < 0.01 * luas_region):
            continue
        perim = cv2.arcLength(c, True)
        if perim == 0:
            continue
        bulat = 4 * np.pi * luas / (perim ** 2)
        if bulat < 0.35:          # lesi cenderung membulat
            continue
        lesi.append(c)
    return len(lesi), lesi


# ── Penyimpulan (inference) ────────────────────────────────────────────

def _simpulkan_jenis_kulit(regions: dict[str, FiturRegion]) -> tuple[str, float]:
    """Aturan T-zone vs pipi.

    - T-zone & pipi sama-sama berkilap  -> berminyak
    - T-zone berkilap, pipi tidak        -> kombinasi
    - Keduanya kering + tekstur kasar    -> kering
    - Selain itu                         -> normal
    """
    tzone = np.mean([regions[r].kilap for r in TZONE if r in regions] or [0.0])
    pipi = np.mean([regions[r].kilap for r in PIPI if r in regions] or [0.0])
    tekstur_pipi = np.mean([regions[r].tekstur for r in PIPI if r in regions] or [0.0])

    selisih = tzone - pipi
    tinggi, rendah = AMBANG["kilap_tinggi"], AMBANG["kilap_rendah"]

    if tzone >= tinggi and pipi >= tinggi:
        jenis, skor = "berminyak", min(1.0, tzone / (tinggi * 1.6))
    elif tzone >= tinggi and selisih >= AMBANG["selisih_tzone"]:
        jenis, skor = "kombinasi", min(1.0, selisih / (AMBANG["selisih_tzone"] * 2))
    elif tzone <= rendah and pipi <= rendah:
        if tekstur_pipi >= AMBANG["tekstur_kasar"]:
            jenis, skor = "kering", min(1.0, tekstur_pipi / (AMBANG["tekstur_kasar"] * 1.5))
        else:
            jenis, skor = "normal", 0.6
    elif selisih >= AMBANG["selisih_tzone"]:
        jenis, skor = "kombinasi", 0.55
    else:
        jenis, skor = "normal", 0.5
    return jenis, round(float(np.clip(skor, 0.3, 0.95)), 2)


def _simpulkan_jerawat(total_lesi: int) -> str:
    if total_lesi >= AMBANG["lesi_berat"]:
        return "berat"
    if total_lesi >= AMBANG["lesi_sedang"]:
        return "sedang"
    if total_lesi >= AMBANG["lesi_ringan"]:
        return "ringan"
    return "bersih"


# ── Pintu masuk utama ──────────────────────────────────────────────────

def analisis_wajah(bgr: np.ndarray, gambar_overlay: bool = True) -> HasilAnalisis:
    """Analisis satu citra wajah (BGR, seperti keluaran cv2.imread)."""
    if bgr is None or bgr.size == 0:
        return HasilAnalisis(False, "Citra kosong atau gagal dibaca.")

    h0, w0 = bgr.shape[:2]
    if w0 < MIN_LEBAR:
        return HasilAnalisis(
            False,
            f"Resolusi terlalu kecil ({w0}px). Minimal {MIN_LEBAR}px lebar "
            "agar tekstur kulit masih terbaca.",
        )

    # Batasi ukuran agar pemrosesan cepat dan ambang batas konsisten
    skala = min(1.0, 1024.0 / max(h0, w0))
    if skala < 1.0:
        bgr = cv2.resize(bgr, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)

    bgr = normalisasi_pencahayaan(bgr)
    h, w = bgr.shape[:2]

    landmarks = _deteksi_landmark(bgr)
    if landmarks is None:
        return HasilAnalisis(
            False,
            "Wajah tidak terdeteksi. Pastikan wajah menghadap kamera, "
            "tidak tertutup rambut/masker, dan pencahayaan merata.",
        )

    masks = _masker_region(landmarks, w, h)

    regions: dict[str, FiturRegion] = {}
    semua_lesi = []
    for nama, mask in masks.items():
        jumlah, kontur = _deteksi_lesi(bgr, mask)
        regions[nama] = FiturRegion(
            nama=nama,
            kilap=round(_fitur_kilap(bgr, mask), 4),
            tekstur=round(_fitur_tekstur(bgr, mask), 1),
            kemerahan=round(_fitur_kemerahan(bgr, mask), 2),
            jumlah_lesi=jumlah,
            luas_piksel=int(np.count_nonzero(mask)),
        )
        semua_lesi.extend(kontur)

    jenis, kepercayaan = _simpulkan_jenis_kulit(regions)
    total_lesi = sum(r.jumlah_lesi for r in regions.values())
    kemerahan = float(np.mean([r.kemerahan for r in regions.values()]))

    overlay = None
    if gambar_overlay:
        overlay = bgr.copy()
        warna = {
            "dahi": (255, 190, 80), "hidung": (80, 220, 255),
            "pipi_kiri": (120, 255, 120), "pipi_kanan": (120, 255, 120),
            "dagu": (220, 140, 255),
        }
        for nama, mask in masks.items():
            kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, kontur, -1, warna.get(nama, (200, 200, 200)), 2)
        cv2.drawContours(overlay, semua_lesi, -1, (40, 40, 255), 2)

    return HasilAnalisis(
        berhasil=True,
        jenis_kulit=jenis,
        kepercayaan_jenis_kulit=kepercayaan,
        tingkat_jerawat=_simpulkan_jerawat(total_lesi),
        total_lesi=total_lesi,
        kemerahan_rerata=kemerahan,
        regions=regions,
        overlay=overlay,
        metode="heuristik",
    )
