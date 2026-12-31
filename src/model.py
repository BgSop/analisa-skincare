"""
Tahap 2 — model CNN.

Modul ini TIDAK dipakai pada mode heuristik. Aktifkan setelah dataset
berlabel tersedia. Lepas komentar torch/torchvision di requirements.txt.

Struktur dataset yang diharapkan (format ImageFolder):

    data/dataset/jenis_kulit/
        train/ kering/  normal/  berminyak/  kombinasi/
        val/   kering/  normal/  berminyak/  kombinasi/
    data/dataset/jerawat/
        train/ bersih/  ringan/  sedang/  berat/
        val/   ...

Jalankan:  python -m src.model --tugas jenis_kulit --epoch 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    MODEL_DIR, DATA_DIR, KELAS_JENIS_KULIT, KELAS_JERAWAT,
    MODEL_JENIS_KULIT, MODEL_JERAWAT,
)

TUGAS = {
    "jenis_kulit": (KELAS_JENIS_KULIT, MODEL_JENIS_KULIT),
    "jerawat": (KELAS_JERAWAT, MODEL_JERAWAT),
}


def bangun_model(jumlah_kelas: int):
    """MobileNetV3-Small: ringan, inferensi <1 detik di CPU."""
    import torch.nn as nn
    from torchvision import models
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, jumlah_kelas)
    return m


def transformasi(latih: bool):
    from torchvision import transforms
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if latih:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            # Jitter warna dibatasi: perubahan hue berlebihan akan merusak
            # sinyal kemerahan yang justru jadi penanda lesi.
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(), norm,
    ])


def latih(tugas: str, epoch: int = 20, batch: int = 32, lr: float = 3e-4):
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from sklearn.metrics import classification_report, confusion_matrix

    kelas, simpan_ke = TUGAS[tugas]
    akar = DATA_DIR / "dataset" / tugas
    if not (akar / "train").exists():
        raise SystemExit(f"Dataset belum ada di {akar}/train — lihat docstring modul ini.")

    ds_train = ImageFolder(akar / "train", transform=transformasi(True))
    ds_val = ImageFolder(akar / "val", transform=transformasi(False))
    dl_train = DataLoader(ds_train, batch_size=batch, shuffle=True, num_workers=2)
    dl_val = DataLoader(ds_val, batch_size=batch, num_workers=2)

    perangkat = "cuda" if torch.cuda.is_available() else "cpu"
    model = bangun_model(len(ds_train.classes)).to(perangkat)

    # Kelas tidak seimbang (grade berat selalu minoritas) -> bobot kelas
    hitung = torch.bincount(torch.tensor(ds_train.targets), minlength=len(ds_train.classes))
    bobot = (hitung.sum() / (len(hitung) * hitung.clamp(min=1))).float().to(perangkat)
    kriteria = torch.nn.CrossEntropyLoss(weight=bobot)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch)

    akurasi_terbaik = 0.0
    MODEL_DIR.mkdir(exist_ok=True)

    for ep in range(1, epoch + 1):
        model.train()
        for x, y in dl_train:
            x, y = x.to(perangkat), y.to(perangkat)
            opt.zero_grad()
            kriteria(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        benar = total = 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in dl_val:
                p = model(x.to(perangkat)).argmax(1).cpu()
                benar += (p == y).sum().item()
                total += y.numel()
                y_true += y.tolist(); y_pred += p.tolist()
        akurasi = benar / max(total, 1)
        print(f"epoch {ep:>3}/{epoch}  akurasi_val={akurasi:.4f}")

        if akurasi > akurasi_terbaik:
            akurasi_terbaik = akurasi
            torch.save({"state_dict": model.state_dict(), "kelas": ds_train.classes}, simpan_ke)

    print(f"\nAkurasi validasi terbaik: {akurasi_terbaik:.4f} -> {simpan_ke}")
    print(classification_report(y_true, y_pred, target_names=ds_val.classes, zero_division=0))
    print(confusion_matrix(y_true, y_pred))


def muat_model(tugas: str):
    """Kembalikan (model, daftar_kelas) atau None bila belum ada bobot."""
    import torch
    _, path = TUGAS[tugas]
    if not Path(path).exists():
        return None
    ckpt = torch.load(path, map_location="cpu")
    model = bangun_model(len(ckpt["kelas"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["kelas"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tugas", choices=list(TUGAS), required=True)
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    latih(a.tugas, a.epoch, a.batch, a.lr)
