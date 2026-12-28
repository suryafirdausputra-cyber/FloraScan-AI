"""Fungsi inferensi yang juga dipakai oleh pengujian."""
from pathlib import Path
from io import BytesIO
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

# Cari model relatif terhadap file ini agar aplikasi tetap berjalan dari direktori kerja lain.
BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
# Kunci mengikuti nama folder Kaggle. Nilai di kanan adalah nama yang dibaca pengguna.
NAMES = {
    "daisy": "Daisy", "dandelion": "Dandelion", "lily": "Lili", "orchid": "Anggrek",
    "rose": "Mawar", "sunflower": "Bunga matahari", "tulip": "Tulip",
}


# Baca hasil pelatihan dan pastikan ketujuh label punya nama untuk ditampilkan.
def metadata():
    info = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    if set(info["labels"]) != set(NAMES) or len(info["labels"]) != 7:
        raise ValueError("Daftar kelas model tidak sesuai dengan aplikasi.")
    return info


# Poin 3 · Validasi ukuran file dan resolusi sebelum seluruh piksel diproses.
def open_image(content):
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Ukuran foto melebihi 10 MB.")
    with Image.open(BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 24_000_000:
            raise ValueError("Resolusi terlalu besar. Gunakan foto di bawah 24 megapiksel.")
        # Sesuaikan orientasi kamera, lalu pastikan foto abu-abu maupun berwarna memiliki tiga kanal RGB.
        return ImageOps.exif_transpose(im).convert("RGB")


# Poin 4 · Samakan ukuran foto dan susunan piksel dengan masukan model di notebook.
def tensor(image, side):
    rgb = image.resize((side, side), Image.Resampling.BILINEAR)
    # Pembagian 255 serta normalisasi ImageNet ada di dalam kedua grafik ONNX.
    # Dari [tinggi, lebar, warna] menjadi [1 foto, 3 warna, 160 baris, 160 kolom].
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None])


# Buka model yang sudah dilatih. Eksekusi memakai CPU laptop sehingga prediksi tidak memerlukan GPU.
def load_model(name):
    if name not in ("CNN", "MobileNetV2"):
        raise ValueError("Nama model tidak dikenal.")
    config = ort.SessionOptions()
    # Batasi jumlah thread agar aplikasi tidak memakai semua inti CPU untuk satu prediksi.
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    return ort.InferenceSession(str(ART / (name + ".onnx")), config, providers=["CPUExecutionProvider"])


# Keluaran mentah model disebut logit. Ambil tujuh logit untuk satu foto.
def predict(session, image, side):
    logits = session.run(None, {"image": tensor(image, side)})[0][0]
    # Tolak keluaran yang jumlah kelasnya salah atau memuat nilai tak hingga atau NaN.
    if logits.shape != (7,) or not np.isfinite(logits).all():
        raise ValueError("Keluaran model tidak valid.")
    # Softmax mengubah logit menjadi skor dengan total 1. Kurangi nilai maksimum agar eksponen tetap stabil.
    exps = np.exp(logits - logits.max())
    return exps / exps.sum()
