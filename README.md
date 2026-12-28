# FloraScan AI

**Klasifikasi jenis bunga berdasarkan citra digital menggunakan CNN dan MobileNetV2**

UAP Pembelajaran Mesin · Nature · Image

[Buka demo langsung](https://suryafirdausputra-cyber.github.io/FloraScan-AI/) · [Notebook dan hasil pelatihan](notebooks/FloraScan.ipynb) · [Grafik evaluasi](artifacts/evaluasi.png)

## Masalah dan tujuan

Kemiripan bentuk kelopak dan warna membuat beberapa bunga sulit dibedakan dari satu foto. Proyek ini menguji apakah transfer learning dengan MobileNetV2 menghasilkan lebih sedikit kesalahan daripada CNN yang dilatih dari awal pada tujuh kelas bunga yang sama.

FloraScan membantu pengguna mengenali satu bunga dari foto. Aplikasi menampilkan prediksi kedua model, tiga skor tertinggi, rincian tujuh kelas, serta hasil evaluasi. Objek di luar tujuh jenis bunga akan tetap mendapat label. Skor softmax tidak menjamin bahwa sebuah foto benar-benar memuat bunga.

## Panduan enam poin penilaian

Untuk menelusuri kode di VS Code, tekan **Ctrl+Shift+F** lalu cari `Poin 1`, `Poin 2`, dan seterusnya. Di GitHub, buka tautan pada tabel. Nomor bagian notebook mengacu pada judul di dalam notebook.

| Poin dan bobot | Lokasi bukti | Apa yang diperlihatkan |
|---|---|---|
| 1. Pemilihan dataset dan permasalahan (10) | [Masalah dan tujuan](#masalah-dan-tujuan), [sumber dan distribusi](#data-dan-pencegahan-kebocoran), [audit data](audit.py#L8-L32) | Mengapa jenis bunga dapat tertukar, dari mana foto diperoleh, dan bagaimana 44 salinan identik ditemukan. |
| 2. Kesesuaian proyek (10) | [Notebook bagian 1–3](notebooks/FloraScan.ipynb), [tabel data](app.py#L171-L185), [metode](#metode) | 11.487 gambar unik dan 7 kelas melampaui syarat 5.000 gambar dan 3 kelas. CNN dan MobileNetV2 memakai pembagian data yang sama. |
| 3. Program berjalan tanpa kesalahan (10) | [Empat tes](tests/test_flora.py#L10-L79), [validasi gambar](flowers.py#L28-L37), [demo](https://suryafirdausputra-cyber.github.io/FloraScan-AI/) | Jalankan `pdm run test`. Di tab **Identifikasi**, pilih foto lalu ganti model. Tes unggahan juga memeriksa respons terhadap file rusak. |
| 4. Implementasi dan analisis model (10) | [Notebook bagian 3–4](notebooks/FloraScan.ipynb), [inferensi lokal](flowers.py#L39-L66), [metrik](artifacts/metrics.json) | Cari `FlowerNet` untuk arsitektur, `fit` untuk pelatihan, dan `evaluate` untuk pengukuran akurasi serta F1 makro. |
| 5. Penjelasan hasil analisis (20) | [Hasil dan analisis](#hasil-dan-analisis), [grafik dan matriks](artifacts/evaluasi.png), [logika analisis](app.py#L141-L168) | Tunjukkan mengapa bobot dipilih dari validasi dan jelaskan selisih 61 kesalahan pada data uji. Baca baris daisy sebagai contoh. |
| 6. Deployment, fungsi, dan kreativitas web (10) | [Demo publik](https://suryafirdausputra-cyber.github.io/FloraScan-AI/), [tampilan dan perbandingan](index.html#L137-L169), [pemrosesan di browser](index.html#L170-L261), [Streamlit](app.py#L71-L138) | Tunjukkan tiga tab, pratinjau foto, tiga prediksi teratas, rincian skor kedua model, serta grafik. GitHub Pages menjalankan ONNX di browser tanpa bergantung pada server laptop. |

**Cara membedakan hasil uji dan hasil satu foto.** Skor saat memilih foto menunjukkan preferensi model untuk foto itu. Akurasi 99,48% dihitung dari 1.148 prediksi benar pada 1.154 gambar uji. Untuk melihat bukti eksperimen, buka tab **Evaluasi model**.

## Menjalankan aplikasi dari VS Code

Buka folder `FloraScan-AI` dan tekan **F5** untuk menjalankan Streamlit dengan konfigurasi Python yang disediakan. Alternatif dari terminal PowerShell di folder ini dengan lingkungan yang sudah dibuat

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Buka [aplikasi lokal](http://127.0.0.1:8501). Untuk menghentikan server yang dijalankan dari terminal, tekan Ctrl+C. Jika port sudah terpakai oleh sesi aplikasi yang sama, cukup buka alamat tersebut.

Untuk instalasi baru, gunakan Python 3.12 dan PDM.

```powershell
pdm install
pdm run start
```

Atau gunakan pip dalam lingkungan virtual terpisah.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Pilih foto JPG, PNG, atau WebP berukuran maksimal 10 MB dan 24 megapiksel. Foto diproses di memori. Menu contoh menggunakan foto pertama dari tiap folder di `../archive/flowers/test/` jika tersedia. Model ONNX sudah dilatih sehingga fitur unggah berjalan tanpa folder dataset, GPU, atau koneksi Colab.

## Data dan pencegahan kebocoran

[Flower Datasets oleh junkal di Kaggle](https://www.kaggle.com/datasets/junkal/flowerdatasets) berisi foto dari Flickr. Semua kelas menggunakan urutan alfabetis yang sama saat training dan prediksi.

| Kelas | Latih | Validasi | Uji |
|---|---:|---:|---:|
| Daisy | 1.229 | 352 | 176 |
| Dandelion | 1.045 | 299 | 149 |
| Lili | 1.127 | 324 | 162 |
| Anggrek | 1.291 | 370 | 186 |
| Mawar | 1.040 | 298 | 149 |
| Bunga matahari | 1.197 | 342 | 172 |
| Tulip | 1.100 | 319 | 160 |
| **Setelah pemeriksaan** | **8.029** | **2.304** | **1.154** |
| Sebelum pemeriksaan | 8.069 | 2.306 | 1.156 |

Dari 11.531 file pada ZIP, 44 salinan identik disisihkan sehingga tersisa 11.487 gambar unik berdasarkan SHA-256. Jika sebuah gambar muncul di beberapa bagian, versi uji diprioritaskan, disusul validasi lalu latih. Foto yang mirip atau disimpan ulang dengan kompresi berbeda mungkin masih ada. Pembagian asli selain duplikat dipertahankan. File pengguna tetap utuh.

Jalankan `python audit.py` untuk mencocokkan isi hasil ekstraksi dengan `../archive.zip`. SHA-256 ZIP yang sama diperoleh di Colab dan laptop.

```text
01b6b7a1f21e196d194b0e533fc983fc4fd8e73ab1dcfc827e34da1b05451408
```

## Metode

Gambar dikoreksi menurut orientasi EXIF, diubah menjadi RGB lalu diubah ukurannya ke 160 × 160 dengan interpolasi bilinear. Augmentasi latih mencakup pembalikan horizontal acak dan perubahan kecerahan antara 85% dan 115%. Model menerima tensor NCHW float32 pada rentang 0–255. Normalisasi ImageNet sudah ada di dalam model.

| Konfigurasi | CNN | MobileNetV2 |
|---|---|---|
| Fitur | 4 blok, masing-masing 2 konvolusi dengan BatchNorm dan ReLU | Bobot awal ImageNet, blok 0–12 dibekukan |
| Parameter total | 842.535 | 2.232.839 |
| Laju belajar awal fitur | 0,001 | 0,00015 |
| Epoch | 12 | 8 |
| Epoch terpilih | 12 | 6 |

Keduanya menggunakan global average pooling, dropout 0,3 dan lapisan linear untuk tujuh kelas. Optimizer AdamW menggunakan weight decay 0,001, laju belajar awal kepala klasifikasi 0,001, penjadwalan kosinus, batch 96, dan cross-entropy dengan label smoothing 0,05. Pelatihan berlangsung di Google Colab dengan Tesla T4. Seed 42 digunakan untuk pengacakan. Versi pustaka, perangkat dan operasi GPU bisa menyebabkan hasil pelatihan ulang sedikit berbeda.

## Hasil dan analisis

Bobot setiap model dan pilihan utama aplikasi ditentukan dari F1 makro validasi sebelum pengujian. F1 makro menghitung F1 masing-masing kelas lalu merata-ratakannya dengan bobot yang sama.

| Model | F1 makro validasi | Akurasi uji | F1 makro uji | Salah / 1.154 |
|---|---:|---:|---:|---:|
| CNN | 0,9479 | 94,19% | 0,9416 | 67 |
| **MobileNetV2** | **0,9974** | **99,48%** | **0,9949** | **6** |

**MobileNetV2** menjadi pilihan utama. Akurasi ujinya lebih tinggi 5,29 poin persentase dan model membuat 61 kesalahan lebih sedikit. CNN salah mengenali 18 dari 176 daisy, termasuk tujuh yang diprediksi sebagai anggrek. MobileNetV2 salah mengenali dua daisy sebagai bunga matahari dan mengenali seluruh foto lili, mawar, serta tulip pada bagian uji dengan benar.

Fitur pralatih mungkin membantu membedakan tekstur dan bentuk kelopak. Percobaan ini membandingkan dua konfigurasi lengkap, sehingga pengaruh arsitektur, bobot awal, jumlah epoch, dan laju belajar belum dapat dipisahkan. CNN memiliki berkas lebih kecil. Uji lanjutan perlu memakai foto independen dari berbagai kamera dan latar untuk mengukur kemampuan generalisasi.

![Kurva pelatihan dan matriks kebingungan](artifacts/evaluasi.png)

## Reproduksi dan pengujian

1. Buka [notebook eksperimen](notebooks/FloraScan.ipynb) di Google Colab. Pilih GPU T4 dan jalankan sel berurutan. Notebook mengunduh dataset publik dan bobot awal MobileNetV2, melatih kedua model, lalu mengevaluasi bobot terpilih.
2. Unduh `FloraScan-hasil.zip` dari sel terakhir. Simpan salinan hasil lama sebelum mengekstrak ZIP baru di root proyek. Folder `artifacts/` memuat kedua ONNX, `metrics.json`, grafik, dan contoh verifikasi lokal.
3. Jalankan `pdm run test` atau `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Pengujian mencakup perhitungan ulang metrik, unggah foto, penolakan berkas rusak, pergantian model, serta uji regresi kedua model dengan citra sintetis. Contoh pembanding PyTorch dari Colab ikut diperiksa jika tersedia. Nilai regresi mengacu pada bobot rilis ini dan harus divalidasi ulang bila melatih model baru.

## Demo dan deployment

[Demo GitHub Pages](https://suryafirdausputra-cyber.github.io/FloraScan-AI/) memakai `index.html` dari root cabang `main`. Pilih foto satu bunga, tunggu kedua model selesai dimuat, lalu pilih CNN atau MobileNetV2 untuk membandingkan skor. Tab Evaluasi model memuat hasil uji dan grafik. Tab Tentang data merinci sebaran kelas.

Demo mengambil ONNX Runtime Web 1.31.1 dari jsDelivr dan dua model dari folder `artifacts/`. Foto diproses langsung di browser dengan WebAssembly. Aplikasi tidak mengunggah foto ke server. Pratinjau lokal versi ini dapat dijalankan dengan `python -m http.server 8872 --bind 127.0.0.1` dan dibuka di [port 8872](http://127.0.0.1:8872).

[Streamlit lokal](http://127.0.0.1:8501) menjalankan model yang sama melalui Python. Browser menggunakan Canvas untuk mengubah ukuran foto dan Python menggunakan Pillow. Perbedaan interpolasi dapat mengubah skor, terutama pada gambar dengan detail halus. Angka evaluasi di atas berasal dari pipeline pengujian di Colab.

## Struktur proyek

- `index.html` menjalankan aplikasi web di GitHub Pages.

- `app.py` menggambar antarmuka identifikasi, evaluasi dan informasi data.
- `flowers.py` membaca gambar, menjalankan ONNX Runtime dan menghitung skor.
- `notebooks/FloraScan.ipynb` memuat eksperimen Colab berikut output dan pembahasannya.
- `artifacts/` menyimpan model terlatih dan bukti evaluasi.
- `tests/test_flora.py` memeriksa alur aplikasi dan memastikan konsistensi metrik.
