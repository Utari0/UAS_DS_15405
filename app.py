import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.base import BaseEstimator, TransformerMixin

# =====================================
# 1. CLASS IQR CLIPPER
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
# 2. KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Prediksi Pindah Kerja",
    page_icon="💼",
    layout="wide"
)

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load("model_random_forest.pkl")

model = load_model()


# =====================================
# 3. JUDUL APLIKASI
# =====================================

st.title("💼 Prediksi Keinginan Pindah Kerja")

st.write(
    "Aplikasi ini digunakan untuk memprediksi "
    "apakah seorang peserta pelatihan memiliki "
    "keinginan untuk pindah kerja."
)

st.divider()


# =====================================
# 4. FORM INPUT DATA
# =====================================

st.subheader("Masukkan Data Peserta")

with st.form("form_prediksi"):

    st.markdown("### Informasi Peserta")

    col1, col2 = st.columns(2)

    with col1:
        kode_kota = st.text_input("Kode Kota", "K103")

        indeks_pembangunan_kota = st.number_input(
            "Indeks Pembangunan Kota", 0.0, 1.0, 0.5
        )

        jenis_kelamin = st.text_input("Jenis Kelamin", "Laki-laki")

        pengalaman_relevan = st.text_input(
            "Pengalaman Relevan", "Ada"
        )

        status_kuliah = st.text_input(
            "Status Kuliah", "Tidak kuliah"
        )

        pendidikan = st.text_input("Pendidikan", "S1")
        jurusan = st.text_input("Jurusan", "STEM")

        lama_pengalaman_thn = st.number_input(
            "Lama Pengalaman (Tahun)", min_value=0.0, value=2.0
        )

        ukuran_perusahaan = st.text_input(
            "Ukuran Perusahaan", "50-99"
        )

        tipe_perusahaan = st.text_input(
            "Tipe Perusahaan", "Swasta (PT)"
        )

        jeda_pindah_kerja_thn = st.number_input(
            "Jeda Pindah Kerja (Tahun)", min_value=0.0, value=1.0
        )

        jam_pelatihan = st.number_input(
            "Jam Pelatihan", min_value=0.0, value=40.0
        )

        sumber_info = st.text_input(
            "Sumber Informasi", "Internet"
        )

    with col2:
        skor_tes_awal = st.number_input(
            "Skor Tes Awal", min_value=0.0, value=50.0
        )

        jumlah_modul_selesai = st.number_input(
            "Jumlah Modul Selesai", min_value=0, value=5
        )

        sudah_ajukan_resign = st.text_input(
            "Sudah Mengajukan Resign", "Belum"
        )

        skor_kepuasan_kerja = st.number_input(
            "Skor Kepuasan Kerja", min_value=0.0, value=50.0
        )

        persentase_kenaikan_gaji = st.number_input(
            "Persentase Kenaikan Gaji", min_value=0.0, value=5.0
        )

        jarak_rumah_ke_kantor_km = st.number_input(
            "Jarak Rumah ke Kantor (KM)", min_value=0.0, value=10.0
        )

        kegiatan_ekstrakurikuler = st.text_input(
            "Kegiatan Ekstrakurikuler", "Olahraga"
        )

        akses_lamaran_linkedin = st.text_input(
            "Akses Lamaran LinkedIn", "Kadang"
        )

        estimasi_gaji_bulanan_juta = st.number_input(
            "Estimasi Gaji Bulanan (Juta)", min_value=0.0, value=7.0
        )

        sertifikasi_it = st.text_input(
            "Sertifikasi IT", "Tidak Ada"
        )

        tahun_daftar = st.number_input(
            "Tahun Daftar",
            min_value=2000,
            max_value=2100,
            value=2024
        )

        bulan_daftar = st.number_input(
            "Bulan Daftar",
            min_value=1,
            max_value=12,
            value=1
        )

    st.divider()

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Keinginan Pindah Kerja",
        use_container_width=True
    )


# =====================================
# 5. PROSES PREDIKSI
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

        st.divider()
        st.subheader("Hasil Prediksi")

        if hasil == 1:
            st.warning(
                "⚠️ Peserta diprediksi MEMILIKI KEINGINAN "
                "UNTUK PINDAH KERJA."
            )
        else:
            st.success(
                "✅ Peserta diprediksi TIDAK MEMILIKI "
                "KEINGINAN UNTUK PINDAH KERJA."
            )

        if hasattr(model, "predict_proba"):

            probabilitas = model.predict_proba(data_baru)[0]

            st.write("### Probabilitas Prediksi")

            hasil_probabilitas = pd.DataFrame({
                "Kategori": [
                    str(kelas) for kelas in model.classes_
                ],
                "Probabilitas": probabilitas
            })

            st.bar_chart(
                hasil_probabilitas.set_index("Kategori")
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")


# =====================================
# 6. FOOTER
# =====================================

st.divider()

st.caption(
    "Aplikasi Prediksi Keinginan Pindah Kerja | "
    "UAS Bengkel Koding Data Science"
)