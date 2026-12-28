import io
import json
import unittest
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
from flowers import ART, BASE, load_model, metadata, open_image, predict, tensor


# Poin 3 · Jalankan semua pemeriksaan dengan pdm run test dari folder proyek.
class FloraTests(unittest.TestCase):
    # Poin 4 · Pastikan data latih, validasi, dan uji serta metrik konsisten dengan matriks kebingungan.
    def test_metrics(self):
        meta = metadata()
        self.assertEqual([sum(meta["counts"][p]) for p in ["train", "val", "test"]], [8029,2304,1154])
        for r in meta["models"].values():
            cm = np.array(r["matrix"])
            # Total baris harus cocok dengan jumlah gambar uji kelas tersebut.
            np.testing.assert_array_equal(cm.sum(axis=1), meta["counts"]["test"])
            # Akurasi = jumlah benar pada diagonal dibagi jumlah semua gambar uji.
            self.assertAlmostEqual(np.trace(cm)/cm.sum(), r["test"]["acc"])
            # F1 per kelas = 2 × benar dibagi jumlah aktual dan jumlah prediksi kelas itu. Ambil rata-rata tujuh kelas.
            self.assertAlmostEqual((2*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean(), r["test"]["f1"])
            self.assertEqual(max(t["f1"] for t in r["history"]),r["best"]["f1"])

    # Foto putih memeriksa format masukan dan jumlah skor, bukan ketepatan pengenalan bunga.
    def test_predict(self):
        im = Image.new("RGB",(32, 40),color="white")
        x = tensor(im, 160)
        self.assertEqual(x.shape,(1,3,160,160))
        self.assertEqual(x.min(),255.)
        for n in metadata()["models"]:
            pred = predict(load_model(n), im, 160)
            self.assertAlmostEqual(float(pred.sum()), 1., places=5)

    def test_model_regression(self):
        # Citra sintetis tetap membuat pemeriksaan dapat diulang tanpa foto dari Kaggle.
        arr = (np.arange(160 * 160 * 3) % 256).astype("uint8").reshape(160,160,3)
        fixed = Image.fromarray(arr)
        # Nilai acuan adalah logit model rilis ini. Perubahan bobot atau urutan kanal akan memengaruhi hasil.
        reference = {
            "CNN": [-0.305181,-1.098359,-0.145078,-2.063608,0.940738,-0.721655,1.403316],
            "MobileNetV2": [0.106589,-0.455918,-2.378908,-0.691365,-0.993307,-0.259545,-0.033417],
        }
        for n, expected in reference.items():
            raw = load_model(n).run(None, {"image": tensor(fixed,160)})[0][0]
            np.testing.assert_allclose(raw, expected, atol=2e-4)
        # Bila file pembanding Colab tersedia, cocokkan juga logit ONNX dengan keluaran PyTorch pada foto yang sama.
        if (ART/"check.png").exists() and (ART/"check.json").exists():
            img = open_image((ART/"check.png").read_bytes())
            for n,expected in json.loads((ART/"check.json").read_text()).items():
                raw = load_model(n).run(None, {"image": tensor(img,160)})[0][0]
                np.testing.assert_allclose(raw,expected,atol=2e-5)

    # Simulasikan penggunaan Streamlit tanpa membuka server atau port lokal.
    def test_upload(self):
        app = AppTest.from_file(str(BASE / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs),3)
        # Pakai foto mawar lokal jika ada. Pada salinan GitHub, gunakan gambar buatan untuk menguji alur unggah.
        sample = BASE.parent / "archive" / "flowers" / "test" / "rose"
        if sample.is_dir():
            content = sorted(sample.glob("*.jpg"))[0].read_bytes()
        else:
            buf = io.BytesIO()
            Image.new("RGB",(40,40),"red").save(buf,format="JPEG")
            content = buf.getvalue()
        app.file_uploader[0].upload("contoh.jpg",content,"image/jpeg").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Foto unggahan" in s.value for s in app.caption))
        # Ganti model utama dan pastikan nama pembanding ikut berubah.
        app.radio[0].set_value("CNN").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Pembanding · MobileNetV2" in s.value for s in app.markdown))
        app.file_uploader[0].clear().run()
        # File rusak harus menghasilkan pesan yang bisa dibaca pengguna dan tidak menghentikan aplikasi.
        app.file_uploader[0].upload("rusak.png",b"invalid","image/png").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
