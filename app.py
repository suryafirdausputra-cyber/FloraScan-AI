"""FloraScan AI | Antarmuka Streamlit untuk dua model klasifikasi bunga."""
import base64
import pandas as pd
import streamlit as st
from PIL import Image
from flowers import ART, BASE, NAMES, load_model, metadata, open_image, predict

# Poin 6 · Aplikasi lokal. Versi GitHub Pages memakai index.html dan model ONNX yang sama.
st.set_page_config(page_title="FloraScan AI · Identifikasi bunga", page_icon="🌼", layout="wide")
# Ambil label, ukuran foto, dan hasil eksperimen dari metrics.json yang dibuat di Colab.
info = metadata()
models = info["models"]
labels = info["labels"]
# Simpan model di cache agar Streamlit tidak membuka ulang file ONNX setiap kali pengguna memilih foto.
get_model = st.cache_resource(show_spinner=False)(load_model)
examples = BASE.parent / "archive" / "flowers" / "test"


# Ubah skor desimal ke persen dengan tanda koma untuk tampilan bahasa Indonesia.
def percent(x):
    return f"{x:.2%}".replace(".", ",")


# Atur tampilan judul, panel hasil, dan tata letak layar kecil.
def heading():
    st.markdown("""
    <style>
    .block-container{max-width:1100px;padding-top:2.4rem;padding-bottom:2rem}
    [data-testid="stHeader"]{background:transparent}
    [data-testid="stImage"] img{border-radius:16px}
    .mast{display:flex;align-items:center;justify-content:space-between;
        font:600 16px system-ui;padding-bottom:16px;letter-spacing:-.4px}
    .tiny{font:600 11px system-ui;letter-spacing:1.5px;text-transform:uppercase}
    .mast .tiny{color:#60766b}
    .banner{background:#123e31;border-radius:22px;position:relative;overflow:hidden;
        padding:36px 38px;color:#f8f8ed;margin-bottom:12px}
    .banner .tiny{color:#dce999}
    .banner .big{font:normal clamp(32px,4.4vw,55px)/1.1 Georgia,serif;letter-spacing:-1.8px;margin:14px 0}
    .banner .lede{color:#deebe1;font:15px/1.55 system-ui;max-width:65%}
    .art{width:38%;height:100%;right:0;position:absolute;top:0}
    .result{font:normal 36px/1.2 Georgia,serif;margin:6px 0 16px}
    .value{color:#205b42;font:600 23px system-ui}
    .photo img{width:100%;height:275px;object-fit:contain;background:#e9ede3;border-radius:15px}
    .row{display:flex;justify-content:space-between;font-size:14px;margin:12px 0 5px}
    .bar{background:#e2e8df;border-radius:8px;height:8px;overflow:hidden}
    .bar div{height:100%;background:#6f927e;border-radius:8px}
    .bar .best{background:#226446}
    .small{font-size:13px;color:#536c60;line-height:1.55}
    .eyebrow{margin-top:5px;color:#66766b;font:600 11px system-ui;letter-spacing:1px}
    @media(max-width:680px){.banner{padding:25px 22px}.art{width:26%;opacity:.42}
    .banner .lede{max-width:90%}.mast .tiny{display:none}.block-container{padding-top:3rem}}
    </style>
    <div class="mast"><span>✳ &nbsp;FloraScan AI</span><span class="tiny">Botani &nbsp; / &nbsp; Klasifikasi citra</span></div>
    """, unsafe_allow_html=True)
    # Susun 16 elips mengelilingi pusat bunga untuk membuat ilustrasi tanpa file gambar tambahan.
    petals = "".join(f'<ellipse cx="0" cy="-59" rx="17" ry="51" transform="rotate({i*22.5})"/>'
                     for i in range(16))
    st.markdown(f"""
    <div class="banner">
    <div class="tiny">7 jenis bunga &nbsp; · &nbsp; 2 model</div>
    <div class="big">Bunga apa ini?</div>
    <div class="lede">Coba satu foto bunga, lalu bandingkan hasil identifikasi CNN dan MobileNetV2.</div>
    <svg class="art" viewBox="0 0 350 210" aria-hidden="true">
      <path d="M80 245 Q210 186 219 57 M40 230 Q57 153 89 129" stroke="#9db789" stroke-width="4" fill="none"/>
      <path fill="#87a471" d="M151 194Q180 135 319 154Q246 205 151 194M63 202Q66 151 7 158Q12 185 63 202"/>
      <g transform="translate(225 65) rotate(12)" fill="#fff6d9">{petals}<circle r="32" fill="#f4b746"/><circle r="20" fill="#e99535"/></g>
      <g transform="translate(94 122) scale(.57)" fill="#f5b59a">{petals}<circle r="33" fill="#a94b2a"/><circle r="20" fill="#f8c34a"/></g>
    </svg></div>""", unsafe_allow_html=True)


# Poin 3 dan 6 · Dari satu foto ke dua prediksi. Kiri untuk input, kanan untuk hasil.
def classify():
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Pilih foto")
        upload = st.file_uploader("Unggah satu foto bunga", type=["jpg", "jpeg", "png", "webp"],
                                  label_visibility="collapsed")
        st.caption("JPG, PNG, atau WebP hingga 10 MB. Gunakan foto satu bunga dengan pencahayaan cukup.")
        # Prioritaskan foto pengguna. Pilihan contoh hanya tersedia jika folder data uji ada di laptop.
        source = None
        if upload:
            source = upload.getvalue()
        elif examples.is_dir():
            selected = st.selectbox("Atau coba foto dari data uji", labels, format_func=NAMES.get)
            paths = sorted((examples / selected).glob("*"))
            if paths:
                source = paths[0].read_bytes()
        if source is not None:
            # Jika isi file rusak atau resolusi terlalu besar, tampilkan pesan dan hentikan prediksi ini.
            try:
                photo = open_image(source)
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("Foto tidak dapat dibaca. Coba gambar lain dengan resolusi maksimal 24 megapiksel.")
                return
            from io import BytesIO
            # Kecilkan salinan untuk pratinjau. Kedua model tetap menerima foto asli melalui predict().
            thumb = photo.copy()
            thumb.thumbnail((950, 600))
            buffer = BytesIO()
            thumb.save(buffer, "JPEG", quality=88)
            preview = base64.b64encode(buffer.getvalue()).decode("ascii")
            st.markdown(f'<div class="photo"><img alt="Pratinjau bunga" src="data:image/jpeg;base64,{preview}"/></div>', unsafe_allow_html=True)
            st.caption(f"{photo.width} × {photo.height} piksel · " + ("Foto unggahan" if upload else "Contoh dari Kaggle"))
    with right:
        st.subheader("Hasil identifikasi")
        keys = list(models)
        # Pilih model dengan F1 makro validasi tertinggi sebagai tampilan awal.
        name = st.radio("Model", keys, index=keys.index(info["recommended"]), horizontal=True,
                        label_visibility="collapsed")
        if source is None:
            st.info("Unggah foto untuk melihat prediksi dan skor tiap kelas.")
            st.write("Jenis bunga yang dikenali")
            st.write(" · ".join(NAMES.values()))
            return
        # Jalankan kedua model dengan foto yang sama agar perbandingannya setara.
        with st.spinner("Membaca foto…"):
            scores = {n: predict(get_model(n), photo, info["side"]) for n in models}
        # Pasangkan setiap skor dengan nama kelas sesuai urutan pelatihan, kemudian urutkan dari terbesar.
        ranked = sorted(zip(labels, scores[name]), key=lambda kv: -kv[1])
        label, score = ranked[0]
        st.markdown(f'<div class="result">{NAMES[label]} &nbsp;<span class="value">{percent(score)}</span></div>',
                    unsafe_allow_html=True)
        # Ambang 60% hanya memicu saran mengambil foto ulang. Prediksi tetap ditampilkan.
        if score < .6:
            st.warning("Skor teratas di bawah 60%. Coba foto bunga lebih dekat.")
        for flower, prob in ranked[:3]:
            st.markdown(f'<div class="row"><span>{NAMES[flower]}</span><b>{percent(prob)}</b></div>'
                        f'<div class="bar"><div class="{"best" if flower == label else ""}" style="width:{prob*100:.3f}%"></div></div>',
                        unsafe_allow_html=True)
        # Gunakan skor tertinggi dari model yang tidak dipilih sebagai pembanding.
        other = next(k for k in models if k != name)
        alt = scores[other]
        st.write("")
        st.markdown(f"**Pembanding · {other}**  \n{NAMES[labels[alt.argmax()]]} ({percent(alt.max())})")
        with st.expander("Lihat skor ketujuh kelas"):
            st.table(pd.DataFrame({n: [percent(p) for p in s] for n,s in scores.items()},
                                  index=[NAMES[k] for k in labels]))
        st.caption("Skor menunjukkan pilihan relatif model. Foto objek lain tetap akan diberi salah satu dari tujuh label.")


# Poin 4 dan 5 · Tampilkan hasil uji dari notebook. Foto yang baru dipilih tidak mengubah metrik ini.
def results():
    st.subheader("Perbandingan pada 1.154 gambar uji")
    st.caption("Bobot terbaik setiap model dipilih berdasarkan F1 makro validasi. Data uji dipakai setelah pemilihan selesai.")
    # Baris matriks = kelas asli. Elemen diagonal = jawaban benar. Sisanya adalah kesalahan.
    st.table(pd.DataFrame([{"Model": n, "Epoch terbaik": m["best"]["epoch"],
                            "Akurasi uji": percent(m["test"]["acc"]), "F1 makro uji": percent(m["test"]["f1"]),
                            "Salah klasifikasi": sum(sum(row)-row[i] for i,row in enumerate(m["matrix"]))}
                           for n,m in models.items()]).set_index("Model"))
    # Kalikan selisih akurasi dengan 100 untuk mendapatkan selisih dalam poin persentase.
    first, second = sorted(models, key=lambda n: models[n]["test"]["acc"], reverse=True)
    gap = (models[first]["test"]["acc"] - models[second]["test"]["acc"]) * 100
    delta = f"{gap:.2f}".replace(".", ",")
    st.markdown(f"Selisih akurasi uji **{first}** dan **{second}** sebesar {delta} poin persentase. "
                f"Model pilihan berdasarkan F1 makro validasi adalah **{info['recommended']}**.")
    for name, model in models.items():
        rows = model["matrix"]
        # Cari baris dengan jumlah kesalahan terbesar untuk menjelaskan kelemahan tiap model.
        i = max(range(len(rows)), key=lambda j: sum(rows[j]) - rows[j][j])
        wrong = sum(rows[i]) - rows[i][i]
        if wrong:
            st.write(f"{name} paling sering salah mengenali {NAMES[labels[i]]} "
                     f"({wrong} dari {sum(rows[i])} gambar).")
    st.image(str(ART / "evaluasi.png"), width="stretch")
    with st.expander("Rincian per kelas"):
        name = st.selectbox("Pilih model", list(models))
        st.table(pd.DataFrame({NAMES[k]:models[name]["report"][k] for k in labels}).T.round(4))
    st.caption("Sumber foto berasal dari satu dataset. Hasil ini belum mengukur kinerja pada foto dari sumber lain.")


# Poin 1 dan 2 · Jelaskan asal data, jumlah gambar setelah deduplikasi, dan model yang dibandingkan.
def dataset():
    st.subheader("Tujuh jenis bunga")
    st.markdown("Sumber gambar dari [Flower Datasets oleh junkal di Kaggle](https://www.kaggle.com/datasets/junkal/flowerdatasets). "
                "Dari 11.531 file, 44 salinan identik disisihkan berdasarkan SHA-256. "
                "Prioritas penyimpanan gambar adalah uji, validasi, lalu latih.")
    df = pd.DataFrame(info["counts"], index=[NAMES[k] for k in labels])
    df = df[["train","val","test"]].rename(columns={"train":"Latih","val":"Validasi","test":"Uji"})
    # Jumlahkan tiap baris untuk total per jenis, lalu tiap kolom untuk total per bagian data.
    df["Total"] = df.sum(axis=1)
    df.loc["Total"] = df.sum()
    st.table(df)
    st.markdown("**CNN** belajar dari awal melalui empat blok konvolusi. **MobileNetV2** memakai bobot awal ImageNet. "
                "Blok akhir dan kepala klasifikasi dilatih untuk tujuh kelas. Keduanya menerima gambar RGB 160 × 160 piksel.")


# Titik awal antarmuka. Setiap tab memanggil fungsi yang mengisi bagiannya sendiri.
heading()
scan, evaluation, about = st.tabs(["Identifikasi", "Evaluasi model", "Tentang data"])
with scan:
    classify()
with evaluation:
    results()
with about:
    dataset()
