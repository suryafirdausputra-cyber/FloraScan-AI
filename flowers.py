"""Fungsi inferensi yang juga dipakai oleh pengujian."""
from pathlib import Path
from io import BytesIO
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
NAMES = {
    "daisy": "Daisy", "dandelion": "Dandelion", "lily": "Lili", "orchid": "Anggrek",
    "rose": "Mawar", "sunflower": "Bunga matahari", "tulip": "Tulip",
}


def metadata():
    info = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    if set(info["labels"]) != set(NAMES) or len(info["labels"]) != 7:
        raise ValueError("Daftar kelas model tidak sesuai dengan aplikasi.")
    return info


def open_image(content):
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Ukuran foto melebihi 10 MB.")
    with Image.open(BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 24_000_000:
            raise ValueError("Resolusi terlalu besar. Gunakan foto di bawah 24 megapiksel.")
        return ImageOps.exif_transpose(im).convert("RGB")


def tensor(image, side):
    rgb = image.resize((side, side), Image.Resampling.BILINEAR)
    # Pembagian 255 serta normalisasi ImageNet ada di dalam kedua grafik ONNX.
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None])


def load_model(name):
    if name not in ("CNN", "MobileNetV2"):
        raise ValueError("Nama model tidak dikenal.")
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    return ort.InferenceSession(str(ART / (name + ".onnx")), config, providers=["CPUExecutionProvider"])


def predict(session, image, side):
    logits = session.run(None, {"image": tensor(image, side)})[0][0]
    if logits.shape != (7,) or not np.isfinite(logits).all():
        raise ValueError("Keluaran model tidak valid.")
    exps = np.exp(logits - logits.max())
    return exps / exps.sum()
