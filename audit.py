"""Cocokkan folder lokal dengan arsip dan periksa duplikat lintas bagian."""
import collections
import hashlib
from pathlib import Path
from zipfile import ZipFile
import zlib

here = Path(__file__).resolve().parent.parent
seen = {}
duplicates = collections.Counter()
counts = collections.Counter()
with ZipFile(here / 'archive.zip') as z:
    for info in sorted(z.infolist(), key=lambda x: x.filename):
        path = here / 'archive' / info.filename
        data = path.read_bytes()
        assert zlib.crc32(data) == info.CRC, path
        _, split, label, _ = info.filename.split('/')
        counts[split, label] += 1
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            duplicates[(seen[digest], split)] += 1
        seen[digest] = split
print('Jumlah per folder:', counts)
print('Total:', sum(counts.values()), 'Unik:', len(seen), 'Duplikat:', duplicates)
