"""Cocokkan folder lokal dengan arsip dan periksa duplikat lintas bagian."""
import collections
import hashlib
from pathlib import Path
from zipfile import ZipFile
import zlib

# Poin 1 dan 2 · Jalankan dari folder proyek. ZIP dan hasil ekstraksinya berada satu tingkat di atasnya.
here = Path(__file__).resolve().parent.parent
# Simpan bagian data terakhir tempat suatu isi file ditemukan untuk melacak duplikat lintas bagian.
seen = {}
duplicates = collections.Counter()
counts = collections.Counter()
# Audit hanya membaca file. Notebook bagian 2 yang menyisihkan salinan saat membentuk data eksperimen.
with ZipFile(here / 'archive.zip') as z:
    for info in sorted(z.infolist(), key=lambda x: x.filename):
        path = here / 'archive' / info.filename
        data = path.read_bytes()
        # Cocokkan CRC32 file hasil ekstraksi dengan catatan di ZIP untuk mendeteksi kerusakan.
        assert zlib.crc32(data) == info.CRC, path
        # Contoh jalur flowers/train/rose/foto.jpg memberi bagian train dan label rose.
        _, split, label, _ = info.filename.split('/')
        counts[split, label] += 1
        # Dua file berbeda nama dapat berisi gambar yang identik. Bandingkan isi file menggunakan SHA-256.
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            # Catat pasangan asal dan lokasi salinan. Foto hasil kompresi ulang bisa memiliki hash yang berbeda.
            duplicates[(seen[digest], split)] += 1
        seen[digest] = split
# Selisih antara jumlah file dan jumlah hash unik merupakan banyaknya salinan identik.
print('Jumlah per folder:', counts)
print('Total:', sum(counts.values()), 'Unik:', len(seen), 'Duplikat:', duplicates)
