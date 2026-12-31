import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.base import BaseEstimator, TransformerMixin

# =====================================
# 1. CLASS IQR CLIPPER
# (harus tetap ada sebelum model dimuat,
#  karena class ini tersimpan di dalam .pkl)
# =====================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.q1_ = np.percentile(X, 25, axis=0)
        self.q3_ = np.percentile(X, 75, axis=0)
        self.iqr_ = self.q3_ - self.q1_

        self.lower_ = self.q1_ - 1.5 * self.iqr_
        self.upper_ = self.q3_ + 1.5 * self.iqr_

        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


# =====================================
# 2. KONFIGURASI & TEMA VISUAL
# =====================================

st.set_page_config(
    page_title="Prediksi Pindah Kerja",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    color: #1c1b1a;
}

/* Latar pastel mint seperti referensi */
.stApp {
    background: linear-gradient(135deg, #d8f0df 0%, #c9ecd9 55%, #d3efe0 100%);
}

/* Sembunyikan chrome bawaan Streamlit */
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* Kanvas utama: kartu putih besar membulat */
.block-container {
    max-width: 1240px;
    background: #fffaf3;
    border-radius: 34px;
    padding: 2.6rem 3rem 2.2rem 3rem;
    margin-top: 1.6rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 24px 60px rgba(46, 84, 62, 0.16);
}

/* Sidebar ikon ramping */
section[data-testid="stSidebar"] {
    background: #f6ede3;
    min-width: 104px !important;
    max-width: 104px !important;
    border-right: none;
}
section[data-testid="stSidebar"] > div { padding-top: 1.4rem; }
[data-testid="stSidebarCollapseButton"] { display: none; }

.nav-logo {
    width: 52px; height: 52px; margin: 0 auto 1.6rem auto;
    background: #1c1b1a; color: #fff; border-radius: 18px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.35rem;
}
.nav-icon {
    width: 52px; height: 52px; margin: 0 auto 0.9rem auto;
    background: #ffffff; color: #3a3733; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.15rem;
    box-shadow: 0 4px 14px rgba(60, 50, 40, 0.06);
}
.nav-icon.active { background: #1c1b1a; color: #ffffff; }
.nav-avatar {
    width: 52px; height: 52px; margin: 2.2rem auto 0 auto;
    background: linear-gradient(135deg, #f3c6d3, #cdbcf2);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; color: #5b4a68;
}

/* Tipografi hero */
.eyebrow {
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: #8a7f72; margin-bottom: 0.7rem;
}
.hero-title {
    font-size: 3.4rem; line-height: 1.06; font-weight: 800;
    letter-spacing: -0.02em; color: #171512; margin: 0 0 1rem 0;
}
.hero-sub {
    font-size: 1.02rem; line-height: 1.65; color: #6f675c;
    max-width: 560px; margin-bottom: 1.4rem;
}
.chip-row { display: flex; gap: 0.55rem; flex-wrap: wrap; margin-bottom: 0.4rem; }
.chip {
    display: inline-flex; align-items: center; gap: 0.45rem;
    background: #ffffff; border: 1px solid #eee3d6; border-radius: 999px;
    padding: 0.5rem 1rem; font-size: 0.86rem; font-weight: 600; color: #3a3733;
}
.chip.dark { background: #1c1b1a; color: #ffffff; border-color: #1c1b1a; }

/* Panel kanan (profil / ringkasan model) */
.side-panel {
    background: #f6ede3; border-radius: 28px; padding: 1.7rem 1.6rem;
}
.side-panel .avatar {
    width: 74px; height: 74px; margin: 0 auto 0.7rem auto;
    background: linear-gradient(135deg, #f3c6d3, #cdbcf2);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.7rem;
}
.side-panel h3 {
    text-align: center; margin: 0 0 0.25rem 0;
    font-size: 1.15rem; font-weight: 700; color: #211e1a;
}
.side-panel .role {
    text-align: center; color: #8a7f72; font-size: 0.86rem; margin-bottom: 1.2rem;
}
.stat-pill {
    background: #ffffff; border-radius: 999px; padding: 0.65rem 1.1rem;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.9rem; font-weight: 600; margin-bottom: 0.9rem;
}
.activity-card { background: #ffffff; border-radius: 20px; padding: 1.1rem 1.2rem; }
.activity-card .label { font-size: 0.8rem; color: #8a7f72; font-weight: 600; }
.activity-card .value { font-size: 1.5rem; font-weight: 800; color: #211e1a; }
.bars { display: flex; align-items: flex-end; gap: 7px; height: 74px; margin-top: 0.8rem; }
.bar { flex: 1; border-radius: 8px 8px 4px 4px; }

/* Kartu kategori pastel */
.cat-card { border-radius: 24px; padding: 1.35rem 1.4rem; min-height: 148px; }
.cat-card .tag {
    display: inline-block; background: rgba(255,255,255,0.75);
    border-radius: 999px; padding: 0.28rem 0.8rem;
    font-size: 0.76rem; font-weight: 700; color: #4a443c; margin-bottom: 0.85rem;
}
.cat-card h4 { margin: 0 0 0.4rem 0; font-size: 1.12rem; font-weight: 700; color: #211e1a; }
.cat-card p { margin: 0; font-size: 0.88rem; line-height: 1.55; color: #5d564c; }
.pink   { background: #f7d3d8; }
.lilac  { background: #ddd3f5; }
.mint   { background: #c9ecd9; }
.peach  { background: #f9dfc4; }

.section-title {
    font-size: 1.45rem; font-weight: 800; letter-spacing: -0.01em;
    color: #171512; margin: 2.2rem 0 0.3rem 0;
}
.section-sub { color: #8a7f72; font-size: 0.94rem; margin-bottom: 1.1rem; }
.group-title {
    font-size: 0.8rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #a2937f; margin: 1.5rem 0 0.4rem 0;
}

/* Form sebagai kartu lembut */
div[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #f0e6d8;
    border-radius: 28px;
    padding: 1.6rem 1.8rem 1.8rem 1.8rem;
    box-shadow: 0 10px 30px rgba(80, 64, 44, 0.05);
}

/* Input membulat */
div[data-baseweb="input"], div[data-baseweb="base-input"] {
    border-radius: 14px !important;
    background: #fffaf3 !important;
    border: 1px solid #eadfce !important;
}
div[data-baseweb="input"]:focus-within {
    border-color: #1c1b1a !important;
    box-shadow: 0 0 0 1px #1c1b1a !important;
}
.stTextInput label, .stNumberInput label {
    font-size: 0.86rem !important; font-weight: 600 !important; color: #4a443c !important;
}
input { font-family: 'Inter', sans-serif !important; }

/* Tombol prediksi: pil hitam */
div[data-testid="stFormSubmitButton"] button {
    background: #1c1b1a !important; color: #ffffff !important;
    border: none !important; border-radius: 999px !important;
    padding: 0.95rem 1.6rem !important;
    font-size: 1rem !important; font-weight: 700 !important;
    transition: transform 0.15s ease, background 0.15s ease;
}
div[data-testid="stFormSubmitButton"] button:hover {
    background: #33302c !important; transform: translateY(-1px);
}

/* Kartu hasil */
.result-card { border-radius: 28px; padding: 2rem 2.1rem; margin-top: 1.6rem; }
.result-card .tag {
    display: inline-block; background: rgba(255,255,255,0.8);
    border-radius: 999px; padding: 0.3rem 0.9rem;
    font-size: 0.78rem; font-weight: 700; color: #4a443c; margin-bottom: 0.9rem;
}
.result-card h3 {
    margin: 0 0 0.5rem 0; font-size: 1.7rem; font-weight: 800;
    letter-spacing: -0.01em; color: #211e1a; line-height: 1.25;
}
.result-card p { margin: 0; color: #5d564c; line-height: 1.65; font-size: 0.96rem; }
.prob-row { margin-top: 1.1rem; }
.prob-head {
    display: flex; justify-content: space-between;
    font-size: 0.88rem; font-weight: 600; color: #4a443c; margin-bottom: 0.35rem;
}
.prob-track { background: rgba(255,255,255,0.75); border-radius: 999px; height: 12px; }
.prob-fill { height: 12px; border-radius: 999px; background: #1c1b1a; }

.footer-note {
    text-align: center; color: #a2937f; font-size: 0.84rem; margin-top: 2.4rem;
}

@media (max-width: 900px) {
    .block-container { padding: 1.6rem 1.2rem; border-radius: 24px; }
    .hero-title { font-size: 2.3rem; }
    section[data-testid="stSidebar"] { display: none; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# =====================================
# 3. MEMUAT MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("model_random_forest.pkl")


try:
    model = load_model()
    model_ready = True
except Exception as e:
    model = None
    model_ready = False
    load_error = e


# =====================================
# 4. SIDEBAR IKON
# =====================================

with st.sidebar:
    st.markdown(
        """
        <div class="nav-logo">💼</div>
        <div class="nav-icon active">⌂</div>
        <div class="nav-icon">▦</div>
        <div class="nav-icon">◉</div>
        <div class="nav-icon">⚙</div>
        <div class="nav-avatar">DS</div>
        """,
        unsafe_allow_html=True,
    )


# =====================================
# 5. HERO + PANEL RINGKASAN MODEL
# =====================================

hero_col, panel_col = st.columns([2.15, 1], gap="large")

with hero_col:
    st.markdown(
        """
        <div class="eyebrow">UAS Bengkel Koding · Data Science</div>
        <h1 class="hero-title">Investasikan<br>langkah kariermu</h1>
        <p class="hero-sub">
            Aplikasi machine learning untuk memprediksi apakah seorang peserta
            pelatihan memiliki keinginan untuk pindah kerja, berdasarkan profil,
            pendidikan, pekerjaan, dan aktivitas pelatihannya.
        </p>
        <div class="chip-row">
            <span class="chip dark">● Prediksi</span>
            <span class="chip">Random Forest</span>
            <span class="chip">25 fitur peserta</span>
            <span class="chip">Hasil + probabilitas</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with panel_col:
    status_text = "Model siap" if model_ready else "Model gagal dimuat"
    st.markdown(
        f"""
        <div class="side-panel">
            <div class="avatar">🌿</div>
            <h3>Prediksi Pindah Kerja</h3>
            <div class="role">Model klasifikasi peserta pelatihan</div>
            <div class="stat-pill"><span>Algoritma</span><span>Random Forest</span></div>
            <div class="activity-card">
                <div class="label">Status model</div>
                <div class="value">{status_text}</div>
                <div class="bars">
                    <div class="bar" style="height:38%;background:#f3c6d3"></div>
                    <div class="bar" style="height:55%;background:#f9dfc4"></div>
                    <div class="bar" style="height:44%;background:#c9ecd9"></div>
                    <div class="bar" style="height:68%;background:#ddd3f5"></div>
                    <div class="bar" style="height:52%;background:#f3c6d3"></div>
                    <div class="bar" style="height:80%;background:#c9ecd9"></div>
                    <div class="bar" style="height:96%;background:#1c1b1a"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if not model_ready:
    st.error(f"Model tidak dapat dimuat: {load_error}")
    st.stop()


# =====================================
# 6. KARTU KATEGORI FITUR
# =====================================

st.markdown('<div class="section-title">Kelompok data peserta</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Empat kelompok fitur yang dibaca model sebelum memberi prediksi.</div>',
    unsafe_allow_html=True,
)

cat_cols = st.columns(4, gap="medium")
categories = [
    ("pink", "Profil", "Siapa pesertanya",
     "Kode kota, indeks pembangunan kota, jenis kelamin, dan pengalaman relevan."),
    ("lilac", "Pendidikan", "Latar belajar",
     "Status kuliah, jenjang pendidikan, dan jurusan yang ditempuh."),
    ("mint", "Pekerjaan", "Kondisi kerja saat ini",
     "Pengalaman, ukuran dan tipe perusahaan, gaji, jarak, dan kepuasan kerja."),
    ("peach", "Pelatihan", "Aktivitas belajar",
     "Jam pelatihan, skor tes awal, modul selesai, sertifikasi, dan sumber informasi."),
]
for col, (color, tag, title, desc) in zip(cat_cols, categories):
    with col:
        st.markdown(
            f"""
            <div class="cat-card {color}">
                <span class="tag">{tag}</span>
                <h4>{title}</h4>
                <p>{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =====================================
# 7. FORM INPUT DATA
# =====================================

st.markdown('<div class="section-title">Masukkan data peserta</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Isi sesuai kondisi peserta, lalu tekan tombol prediksi di bagian bawah.</div>',
    unsafe_allow_html=True,
)

with st.form("form_prediksi"):

    st.markdown('<div class="group-title">Profil &amp; pendidikan</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        kode_kota = st.text_input("Kode Kota", "K103")
        jenis_kelamin = st.text_input("Jenis Kelamin", "Laki-laki")
        status_kuliah = st.text_input("Status Kuliah", "Tidak kuliah")
    with col2:
        indeks_pembangunan_kota = st.number_input(
            "Indeks Pembangunan Kota", 0.0, 1.0, 0.5
        )
        pengalaman_relevan = st.text_input("Pengalaman Relevan", "Ada")
        pendidikan = st.text_input("Pendidikan", "S1")
    with col3:
        jurusan = st.text_input("Jurusan", "STEM")
        tahun_daftar = st.number_input(
            "Tahun Daftar", min_value=2000, max_value=2100, value=2024
        )
        bulan_daftar = st.number_input(
            "Bulan Daftar", min_value=1, max_value=12, value=1
        )

    st.markdown('<div class="group-title">Pekerjaan saat ini</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        lama_pengalaman_thn = st.number_input(
            "Lama Pengalaman (Tahun)", min_value=0.0, value=2.0
        )
        ukuran_perusahaan = st.text_input("Ukuran Perusahaan", "50-99")
        tipe_perusahaan = st.text_input("Tipe Perusahaan", "Swasta (PT)")
    with col2:
        jeda_pindah_kerja_thn = st.number_input(
            "Jeda Pindah Kerja (Tahun)", min_value=0.0, value=1.0
        )
        sudah_ajukan_resign = st.text_input("Sudah Mengajukan Resign", "Belum")
        skor_kepuasan_kerja = st.number_input(
            "Skor Kepuasan Kerja", min_value=0.0, value=50.0
        )
    with col3:
        persentase_kenaikan_gaji = st.number_input(
            "Persentase Kenaikan Gaji", min_value=0.0, value=5.0
        )
        jarak_rumah_ke_kantor_km = st.number_input(
            "Jarak Rumah ke Kantor (KM)", min_value=0.0, value=10.0
        )
        estimasi_gaji_bulanan_juta = st.number_input(
            "Estimasi Gaji Bulanan (Juta)", min_value=0.0, value=7.0
        )

    st.markdown('<div class="group-title">Pelatihan &amp; aktivitas</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        jam_pelatihan = st.number_input("Jam Pelatihan", min_value=0.0, value=40.0)
        skor_tes_awal = st.number_input("Skor Tes Awal", min_value=0.0, value=50.0)
        jumlah_modul_selesai = st.number_input(
            "Jumlah Modul Selesai", min_value=0, value=5
        )
    with col2:
        sumber_info = st.text_input("Sumber Informasi", "Internet")
        kegiatan_ekstrakurikuler = st.text_input(
            "Kegiatan Ekstrakurikuler", "Olahraga"
        )
        akses_lamaran_linkedin = st.text_input("Akses Lamaran LinkedIn", "Kadang")
    with col3:
        sertifikasi_it = st.text_input("Sertifikasi IT", "Tidak Ada")

    st.write("")
    tombol_prediksi = st.form_submit_button(
        "Prediksi Keinginan Pindah Kerja",
        use_container_width=True,
    )


# =====================================
# 8. PROSES & HASIL PREDIKSI
# =====================================

if tombol_prediksi:

    data_baru = pd.DataFrame([{
        'kode_kota': kode_kota,
        'indeks_pembangunan_kota': indeks_pembangunan_kota,
        'jenis_kelamin': jenis_kelamin,
        'pengalaman_relevan': pengalaman_relevan,
        'status_kuliah': status_kuliah,
        'pendidikan': pendidikan,
        'jurusan': jurusan,
        'lama_pengalaman_thn': lama_pengalaman_thn,
        'ukuran_perusahaan': ukuran_perusahaan,
        'tipe_perusahaan': tipe_perusahaan,
        'jeda_pindah_kerja_thn': jeda_pindah_kerja_thn,
        'jam_pelatihan': jam_pelatihan,
        'sumber_info': sumber_info,
        'skor_tes_awal': skor_tes_awal,
        'jumlah_modul_selesai': jumlah_modul_selesai,
        'sudah_ajukan_resign': sudah_ajukan_resign,
        'skor_kepuasan_kerja': skor_kepuasan_kerja,
        'persentase_kenaikan_gaji': persentase_kenaikan_gaji,
        'jarak_rumah_ke_kantor_km': jarak_rumah_ke_kantor_km,
        'kegiatan_ekstrakurikuler': kegiatan_ekstrakurikuler,
        'akses_lamaran_linkedin': akses_lamaran_linkedin,
        'estimasi_gaji_bulanan_juta': estimasi_gaji_bulanan_juta,
        'sertifikasi_it': sertifikasi_it,
        'tahun_daftar': tahun_daftar,
        'bulan_daftar': bulan_daftar
    }])

    try:
        data_baru = data_baru[model.feature_names_in_]
        hasil = model.predict(data_baru)[0]

        if hasil == 1:
            card_color = "pink"
            headline = "Peserta diprediksi memiliki keinginan untuk pindah kerja"
            description = (
                "Pola profil, pekerjaan, dan aktivitas pelatihan peserta ini "
                "menyerupai peserta yang cenderung mencari pekerjaan baru."
            )
        else:
            card_color = "mint"
            headline = "Peserta diprediksi tidak memiliki keinginan untuk pindah kerja"
            description = (
                "Pola profil, pekerjaan, dan aktivitas pelatihan peserta ini "
                "menyerupai peserta yang cenderung bertahan di pekerjaan saat ini."
            )

        prob_html = ""
        if hasattr(model, "predict_proba"):
            probabilitas = model.predict_proba(data_baru)[0]
            labels = {
                0: "Tidak ingin pindah kerja",
                1: "Ingin pindah kerja",
            }
            rows = []
            for kelas, prob in zip(model.classes_, probabilitas):
                label = labels.get(kelas, f"Kelas {kelas}")
                persen = float(prob) * 100
                rows.append(
                    f"""
                    <div class="prob-row">
                        <div class="prob-head">
                            <span>{label}</span><span>{persen:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width:{persen:.1f}%"></div>
                        </div>
                    </div>
                    """
                )
            prob_html = "".join(rows)

        st.markdown(
            f"""
            <div class="result-card {card_color}">
                <span class="tag">Hasil prediksi</span>
                <h3>{headline}</h3>
                <p>{description}</p>
                {prob_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")


# =====================================
# 9. FOOTER
# =====================================

st.markdown(
    '<div class="footer-note">Aplikasi Prediksi Keinginan Pindah Kerja · '
    'UAS Bengkel Koding Data Science</div>',
    unsafe_allow_html=True,
)
