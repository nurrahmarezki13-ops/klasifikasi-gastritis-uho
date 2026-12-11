import streamlit as st
import pandas as pd
import os
from backend import (
    load_and_train_pipeline,
    diagnosis_gastritis_hybrid,
    ATURAN_FAKTA_ANTARA,
    BASIS_ATURAN_GASTRITIS
)
from visualization import (
    plot_probabilitas_risiko,
    plot_confusion_matrix_plotly,
    plot_kurva_overfitting,
    plot_feature_importance
)

st.set_page_config(
    page_title="Sistem Klasifikasi Risiko Gejala Gastritis — UHO",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_css(file_name="styles.css"):
    if os.path.exists(file_name):
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

@st.cache_resource
def init_pipeline():
    return load_and_train_pipeline(
        csv_path="data_gastritis_uho.csv",
        pkl_path="model_terbaik_gastritis.pkl"
    )

pipeline = init_pipeline()

if "halaman" not in st.session_state:
    st.session_state.halaman = "Beranda"
if "hasil_skrining" not in st.session_state:
    st.session_state.hasil_skrining = None
if "input_terakhir" not in st.session_state:
    st.session_state.input_terakhir = None

def pindah_halaman(nama_hal):
    st.session_state.halaman = nama_hal

# Sidebar Navigasi
with st.sidebar:
    st.markdown(
        "<div style='padding: 8px 0 18px 0; border-bottom: 1px solid #DCE9E1; margin-bottom: 18px;'>"
        "<div style='font-size: 11px; font-weight: 700; letter-spacing: 0.08em; color: #477C70; text-transform: uppercase;'>Universitas Halu Oleo</div>"
        "<div style='font-family: Manrope, sans-serif; font-size: 18px; font-weight: 800; color: #173F3A; margin-top: 2px;'>Gastritis Risk AI</div>"
        "<div style='font-size: 12px; color: #78847E; margin-top: 2px;'>Platform Klasifikasi & Inferensi Klinis</div>"
        "</div>",
        unsafe_allow_html=True
    )

    menu_opsi = [
        "Beranda",
        "Klasifikasi Mandiri",
        "Hasil Analisis",
        "Evaluasi Model",
        "Basis Pengetahuan"
    ]
    pilihan = st.radio(
        "Navigasi Utama",
        menu_opsi,
        index=menu_opsi.index(st.session_state.halaman)
    )
    if pilihan != st.session_state.halaman:
        st.session_state.halaman = pilihan
        st.rerun()

    st.markdown("<hr style='border-color: #DCE9E1; margin: 22px 0;'>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='background-color: #F6F5F0; border: 1px solid #DCE9E1; border-radius: 8px; padding: 12px 14px;'>"
        f"<div style='font-size: 11px; font-weight: 700; color: #78847E; text-transform: uppercase;'>Model Klasifikasi Aktif</div>"
        f"<div style='font-size: 13.5px; font-weight: 700; color: #173F3A; margin-top: 2px;'>{pipeline['nama_model_terbaik']}</div>"
        f"<div style='font-size: 11.5px; color: #477C70; margin-top: 4px;'>Sampel Rantau: {pipeline['total_rantau']} Mahasiswa</div>"
        f"</div>",
        unsafe_allow_html=True
    )

# ==============================================================================
# HALAMAN 1: BERANDA / OVERVIEW
# ==============================================================================
if st.session_state.halaman == "Beranda":
    st.markdown(
        "<div class='editorial-hero'>"
        "<div class='editorial-kicker'>Universitas Halu Oleo • Digital Health Research Platform</div>"
        "<h1 class='editorial-title'>Sistem Klasifikasi Risiko Gejala Gastritis Mahasiswa Rantau</h1>"
        "<p class='editorial-lead'>Platform klasifikasi awal berbasis kecerdasan buatan hibrida yang mengintegrasikan pemodelan probabilistik Machine Learning (Naive Bayes & Decision Tree) dengan penalaran pakar Multi-Step Forward Chaining dan Certainty Factor.</p>"
        "</div>",
        unsafe_allow_html=True
    )

    col_intro, col_action = st.columns([7, 4], gap="large")
    with col_intro:
        st.markdown(
            "<div class='clean-surface'>"
            "<div class='surface-title'>Latar Belakang & Fokus Penelitian</div>"
            "<p style='font-size: 14px; line-height: 1.7; color: #34433F;'>"
            "Mahasiswa rantau di Universitas Halu Oleo memiliki kerentanan tinggi terhadap gangguan gastritis akibat perubahan pola makan mandiri, keterlambatan jadwal makan, konsumsi makanan iritatif, paparan kafein, beban stres akademik, serta penggunaan obat pereda nyeri (OAINS) tanpa pengawasan medis. "
            "Sistem ini dirancang untuk memetakan tingkat risiko gejala secara objektif tanpa kebocoran data (<i>data leakage</i>) dan menghasilkan rekomendasi penanganan yang terkalibrasi.</p>"
            "</div>",
            unsafe_allow_html=True
        )

    with col_action:
        st.markdown(
            "<div class='clean-surface'>"
            "<div class='surface-title'>Mulai Evaluasi Mandiri</div>"
            "<div class='surface-caption'>Lengkapi 6 indikator riwayat medis dan kebiasaan harian untuk memperoleh klasifikasi risiko beserta rekomendasi pakar.</div>"
            "</div>",
            unsafe_allow_html=True
        )
        if st.button("Mulai Klasifikasi Mandiri", type="primary", use_container_width=True):
            pindah_halaman("Klasifikasi Mandiri")
            st.rerun()
        if st.button("Lihat Evaluasi Model Penelitian", type="secondary", use_container_width=True):
            pindah_halaman("Evaluasi Model")
            st.rerun()

    st.markdown("### Ringkasan Metodologi & Arsitektur Sistem")
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown(
            "<div class='clean-surface'>"
            "<div class='surface-title'>1. Pemodelan Klasifikasi ML</div>"
            "<p style='font-size: 13.5px; line-height: 1.6; color: #34433F; margin:0;'>"
            "Membandingkan <b>Gaussian Naive Bayes</b>, <b>Multinomial Naive Bayes</b>, dan <b>Decision Tree (Entropy)</b> menggunakan 6 fitur prediktor gaya hidup serta 5 indikator gejala klinis sebagai label target terpisah.</p>"
            "</div>",
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            "<div class='clean-surface'>"
            "<div class='surface-title'>2. Multi-Step Forward Chaining</div>"
            "<p style='font-size: 13.5px; line-height: 1.6; color: #34433F; margin:0;'>"
            "Penelusuran maju dua siklus: <b>Siklus 1</b> menurunkan 4 fakta antara etiologi (<i>Working Memory</i>) dan <b>Siklus 2</b> memadukan fakta antara dengan kelas prediksi ML untuk memicu 9 aturan pakar.</p>"
            "</div>",
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            "<div class='clean-surface'>"
            "<div class='surface-title'>3. Certainty Factor Terkalibrasi</div>"
            "<p style='font-size: 13.5px; line-height: 1.6; color: #34433F; margin:0;'>"
            "Menguantifikasi tingkat keyakinan rekomendasi pakar dengan menggabungkan bobot keyakinan pengguna (<i>CF User</i>), probabilitas model ML, dan bobot kepakaran klinis (<i>CF Pakar</i>).</p>"
            "</div>",
            unsafe_allow_html=True
        )

    st.markdown("### Ringkasan Dataset Penelitian (Mahasiswa Rantau UHO)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Responden Mentah", f"{pipeline['total_raw']} Data")
    d2.metric("Sampel Rantau Bersih", f"{pipeline['total_rantau']} Mahasiswa")
    d3.metric("Data Latih (80%)", f"{pipeline['n_train']} Sampel")
    # ==============================================================================
# HALAMAN 2: KLASIFIKASI MANDIRI (FORMULIR KUESIONER)
# ==============================================================================
elif st.session_state.halaman == "Klasifikasi Mandiri":
    st.markdown("## Klasifikasi Mandiri Faktor Risiko Gastritis")
    st.markdown(
        "<p style='color: #78847E; font-size: 14px; margin-bottom: 20px;'>"
        "Lengkapi keenam indikator riwayat medis dan kebiasaan harian berikut sesuai kondisi aktual Anda selama berkuliah di tempat rantau.</p>",
        unsafe_allow_html=True
    )

    with st.form("form_skrining_gastritis"):
        col_kiri, col_kanan = st.columns(2, gap="large")

        with col_kiri:
            st.markdown("<div class='surface-title'>Kelompok A — Riwayat Medis & Pola Konsumsi</div>", unsafe_allow_html=True)
            st.markdown("<div class='surface-caption'>Indikator kerentanan mukosa lambung dan keteraturan asupan harian.</div>", unsafe_allow_html=True)

            f1 = st.radio(
                "1. Riwayat Diagnosis / Gejala Maag",
                options=["Tidak Pernah", "Ya"],
                help="Pilih 'Ya' jika pernah didiagnosis maag/gastritis oleh tenaga medis atau sering merasakan gejala khas maag."
            )
            f2 = st.selectbox(
                "2. Keteraturan Waktu Makan Harian",
                options=[
                    "0 - Teratur (Makan 3 kali sehari tepat waktu)",
                    "1 - Kadang Telat Makan (Menunda makan 1-2 jam)",
                    "2 - Sering Telat Makan (Menunda makan 2-3 jam)",
                    "3 - Sangat Tidak Teratur (Telat >3 jam / makan 1 kali sehari)"
                ],
                index=1,
                help="Frekuensi keterlambatan jadwal makan utama harian selama perkuliahan."
            )
            f3 = st.selectbox(
                "3. Konsumsi Makanan Iritatif (Pedas / Asam / Santan)",
                options=[
                    "0 - Jarang / Tidak Pernah",
                    "1 - Kadang-kadang",
                    "2 - Sering",
                    "3 - Sangat Sering (Hampir setiap hari)"
                ],
                index=1,
                help="Kebiasaan mengonsumsi makanan pedas, sangat asam, gorengan, atau santan saat perut kosong."
            )

        with col_kanan:
            st.markdown("<div class='surface-title'>Kelompok B — Stimulan, Stres & Medikasi</div>", unsafe_allow_html=True)
            st.markdown("<div class='surface-caption'>Indikator pemicu hipersekresi asam lambung dan erosi obat.</div>", unsafe_allow_html=True)

            f4 = st.selectbox(
                "4. Konsumsi Kopi, Kafein, atau Minuman Bersoda",
                options=[
                    "0 - Jarang / Tidak Pernah",
                    "1 - Kadang-kadang",
                    "2 - Sering",
                    "3 - Sangat Sering (Hampir setiap hari)"
                ],
                index=1,
                help="Frekuensi mengonsumsi kopi, minuman berkafein tinggi, boba, atau soda saat perut kosong."
            )
            f5 = st.radio(
                "5. Tingkat Stres & Beban Tugas Akademik",
                options=["Rendah", "Tinggi"],
                help="Tingkat tekanan psikologis atau kecemasan terkait beban tugas dan ujian perkuliahan."
            )
            f6 = st.selectbox(
                "6. Penggunaan Obat Pereda Nyeri Tanpa Resep (OAINS)",
                options=[
                    "0 - Tidak Pernah / Jarang",
                    "1 - Kadang-kadang",
                    "2 - Sering (Menjadi kebiasaan saat sakit)",
                    "3 - Sangat Sering"
                ],
                index=0,
                help="Frekuensi mengonsumsi obat pereda nyeri seperti Asam Mefenamat atau Ibuprofen tanpa resep dokter."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("Proses Klasifikasi & Inferensi Pakar", type="primary", use_container_width=True)

        if submit_btn:
            input_user = {
                'riwayat_maag': 3 if f1 == "Ya" else 0,
                'pola_makan': int(f2[0]),
                'makanan_iritatif': int(f3[0]),
                'kafein_soda': int(f4[0]),
                'tingkat_stres': 2 if f5 == "Tinggi" else 0,
                'obat_oains': int(f6[0])
            }
            st.session_state.input_terakhir = input_user
            st.session_state.hasil_skrining = diagnosis_gastritis_hybrid(
                pipeline['model_terbaik'],
                input_user
            )
            pindah_halaman("Hasil Analisis")
            st.rerun()

    st.markdown(
        "<div class='medical-notice'>"
        "<b>Catatan Etika & Batasan Klinis:</b> Sistem ini merupakan instrumen klasifikasi awal berbasis kecerdasan buatan untuk edukasi kesehatan mahasiswa rantau dan tidak menggantikan pemeriksaan maupun diagnosis langsung oleh dokter."
        "</div>",
        unsafe_allow_html=True
    )

# ==============================================================================
# HALAMAN 3: HASIL ANALISIS
# ==============================================================================
elif st.session_state.halaman == "Hasil Analisis":
    st.markdown("## Hasil Klasifikasi Risiko & Inferensi Sistem Pakar")

    if st.session_state.hasil_skrining is None:
        st.markdown(
            "<div class='clean-surface' style='text-align:center; padding: 48px 24px;'>"
            "<div class='surface-title'>Belum Ada Data Klasifikasi yang Diproses</div>"
            "<div class='surface-caption'>Silakan isi kuesioner 6 indikator faktor risiko terlebih dahulu pada halaman Klasifikasi Mandiri.</div>"
            "</div>",
            unsafe_allow_html=True
        )
        if st.button("Ke Halaman Klasifikasi Mandiri", type="primary"):
            pindah_halaman("Klasifikasi Mandiri")
            st.rerun()
    else:
        hasil = st.session_state.hasil_skrining
        kelas = hasil['kelas']

        if kelas == 0:
            banner_cls = "risk-banner-low"
            ket_klinis = "Gejala klinis tergolong ringan atau terkendali. Pertahankan keteraturan jadwal makan dan pola hidup sehat."
        elif kelas == 1:
            banner_cls = "risk-banner-med"
            ket_klinis = "Teridentifikasi kombinasi faktor pemicu moderat. Diperlukan penyesuaian jadwal makan dan pembatasan iritan lambung."
        else:
            banner_cls = "risk-banner-high"
            ket_klinis = "Terdeteksi akumulasi faktor risiko tinggi. Sangat disarankan melakukan konsultasi medis di klinik atau puskesmas kampus."

        st.markdown(
            f"<div class='{banner_cls}'>"
            f"<div style='font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:#34433F;'>Kategori Hasil Klasifikasi</div>"
            f"<div style='font-family:Manrope,sans-serif; font-size:26px; font-weight:800; color:#173F3A; margin:4px 0 8px 0;'>{hasil['label']}</div>"
            f"<div style='font-size:14px; color:#34433F; line-height:1.55;'>{ket_klinis}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

        k1, k2, k3 = st.columns(3, gap="medium")
        k1.metric("Algoritma Klasifikasi", pipeline['nama_model_terbaik'])
        k2.metric("Keyakinan Model ML", f"{hasil['keyakinan_ml']}%")
        k3.metric("Certainty Factor Gabungan", f"{hasil['cf_gabungan']}%")

        col_grafik, col_wm = st.columns([5, 6], gap="large")
        with col_grafik:
            st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
            fig_prob = plot_probabilitas_risiko(hasil['probabilitas'], pipeline['nama_model_terbaik'])
            st.plotly_chart(fig_prob, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_wm:
            st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
            st.markdown("<div class='surface-title'>Siklus 1 — Fakta Antara (Working Memory)</div>", unsafe_allow_html=True)
            st.markdown("<div class='surface-caption'>Etiologi pemicu yang diturunkan dari skor input pengguna (CF User × CF Pakar).</div>", unsafe_allow_html=True)
            if len(hasil['fakta_antara']) > 0:
                for fa in hasil['fakta_antara']:
                    st.markdown(
                        f"<div style='border-bottom: 1px solid #ECEBE4; padding: 8px 0;'>"
                        f"<span style='font-weight:700; color:#173F3A;'>[{fa['id']}]</span> {fa['deskripsi']}<br>"
                        f"<span style='font-size:12px; color:#477C70; font-weight:600;'>CF Fakta: {fa['cf_hasil']*100:.2f}% • {fa['sumber']}</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
            else:
                st.info("Tidak ditemukan faktor pemicu berat pada kebiasaan harian responden.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.markdown("<div class='surface-title'>Siklus 2 — Aturan Aktif & Rekomendasi Penanganan Pakar</div>", unsafe_allow_html=True)
        st.markdown("<div class='surface-caption'>Hasil penelusuran maju (Multi-Step Forward Chaining) yang memadukan Fakta Antara dengan hasil klasifikasi Machine Learning.</div>", unsafe_allow_html=True)

        for a in hasil['aturan_aktif']:
            st.markdown(
                f"<div style='background-color:#F6F5F0; border:1px solid #DCE9E1; border-left:4px solid #173F3A; border-radius:8px; padding:16px 20px; margin-bottom:12px;'>"
                f"<div style='display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;'>"
                f"<span style='font-weight:700; font-size:14.5px; color:#173F3A;'>[{a['id']}] {a['nama']}</span>"
                                f"<span style='font-size:12px; font-weight:700; color:#477C70;'>CF Aturan: {a['cf_hasil']*100:.2f}% (CF Pakar: {a['cf_pakar']})</span>"
                f"</div>"
                f"<p style='margin:8px 0 6px 0; font-size:13.5px; color:#34433F; line-height:1.6;'>{a['rekomendasi']}</p>"
                f"<div style='font-size:11.5px; color:#78847E;'>Referensi Klinis: {a['referensi']}</div>"
                f"</div>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Ulangi Klasifikasi Mandiri", type="secondary"):
            pindah_halaman("Klasifikasi Mandiri")
            st.rerun()

    ### `app.py` — Bagian 2B (Tempel langsung di bawah Bagian 2A)
```python
# ==============================================================================
# HALAMAN 4: EVALUASI MODEL PENELITIAN
# ==============================================================================
elif st.session_state.halaman == "Evaluasi Model":
    st.markdown("## Evaluasi Model Klasifikasi & Validasi Empiris")
    st.markdown(
        "<p style='color: #78847E; font-size: 14px; margin-bottom: 20px;'>"
        "Hasil pengujian komparatif pada dataset Mahasiswa Rantau Universitas Halu Oleo (n = 347; 80% data latih, 20% data uji).</p>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
    st.markdown("<div class='surface-title'>1. Perbandingan Metrik Klasifikasi (Stratified 5-Fold CV & Data Uji)</div>", unsafe_allow_html=True)
    st.dataframe(pipeline['df_evaluasi'], use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col_cm1, col_cm2 = st.columns(2, gap="large")
    with col_cm1:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_plotly(pipeline['cm_dict']['Gaussian Naive Bayes'], 'Gaussian Naive Bayes'), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col_cm2:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_plotly(pipeline['cm_dict']['Decision Tree (Entropy)'], 'Decision Tree (Entropy)'), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    col_ov1, col_ov2 = st.columns([5, 6], gap="large")
    with col_ov1:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.markdown("<div class='surface-title'>2. Uji Generalisasi (Latih vs Uji)</div>", unsafe_allow_html=True)
        st.dataframe(pipeline['df_overfitting'], use_container_width=True, hide_index=True)
        st.markdown("<div class='surface-title' style='margin-top:16px;'>3. Uji Keadilan Gender (Fairness Check)</div>", unsafe_allow_html=True)
        st.dataframe(pipeline['df_fairness'], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col_ov2:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.plotly_chart(plot_kurva_overfitting(pipeline['kurva_dt']), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    col_fi1, col_fi2 = st.columns([6, 5], gap="large")
    with col_fi1:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.plotly_chart(plot_feature_importance(pipeline['df_importance']), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col_fi2:
        st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
        st.markdown("<div class='surface-title'>Distribusi Kelas Target (Bebas Data Leakage)</div>", unsafe_allow_html=True)
        st.dataframe(pipeline['df_ringkasan'], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 5: BASIS PENGETAHUAN & INFERENSI PAKAR
# ==============================================================================
elif st.session_state.halaman == "Basis Pengetahuan":
    st.markdown("## Basis Pengetahuan & Arsitektur Inferensi Hibrida")
    st.markdown(
        "<p style='color: #78847E; font-size: 14px; margin-bottom: 20px;'>"
        "Dokumentasi aturan pakar, mekanisme Working Memory, dan formulasi Certainty Factor yang digunakan pada sistem.</p>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='clean-surface'>"
        "<div class='surface-title'>Alur Penalaran Multi-Step Forward Chaining & Certainty Factor</div>"
        "<ol style='font-size: 13.5px; line-height: 1.75; color: #34433F; margin-bottom: 0;'>"
        "<li><b>Pemetaan Keyakinan Pengguna:</b> Skor input kuesioner (0–3) dikonversi ke bobot keyakinan pengguna <i>CF User</i> = {0: 0.0, 1: 0.4, 2: 0.7, 3: 1.0}.</li>"
        "<li><b>Siklus 1 (Inferensi Fakta Antara):</b> Mengevaluasi 4 aturan etiologi (FA1–FA4) untuk menyimpan fakta antara ke dalam <i>Working Memory</i> dengan nilai <code>CF_Fakta = CF_User × CF_Pakar</code>.</li>"
        "<li><b>Siklus 2 (Inferensi Rekomendasi Pakar):</b> Menggabungkan fakta antara di <i>Working Memory</i> bersama kelas prediksi dan probabilitas tertinggi model Machine Learning (<code>CF_ML</code>) untuk memicu aturan rekomendasi R1–R9.</li>"
        "<li><b>Kombinasi Sekuensial:</b> Jika lebih dari satu aturan aktif, tingkat keyakinan akhir dihitung menggunakan rumus <code>CF_Combine = CF1 + CF2 × (1 - CF1)</code>.</li>"
        "</ol></div>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
    st.markdown("<div class='surface-title'>Siklus 1 — Tabel 4 Aturan Pembentukan Fakta Antara</div>", unsafe_allow_html=True)
    df_fa_display = pd.DataFrame([
        {
            'Kode': f['id'],
            'Nama Fakta Antara': f['fakta_hasil'],
            'Deskripsi Etiologi': f['deskripsi'],
            'CF Pakar': f['cf_pakar'],
            'Dasar Klinis / Empiris': f['sumber']
        }
        for f in ATURAN_FAKTA_ANTARA
    ])
    st.dataframe(df_fa_display, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='clean-surface'>", unsafe_allow_html=True)
    st.markdown("<div class='surface-title'>Siklus 2 — Tabel 9 Aturan Rekomendasi Penanganan Pakar</div>", unsafe_allow_html=True)
    df_r_display = pd.DataFrame([
        {
            'Kode': r['id'],
            'Kategori Diagnosis': r['nama'],
            'CF Pakar': r['cf_pakar'],
            'Tindakan / Rekomendasi': r['rekomendasi'],
            'Referensi': r['referensi']
        }
        for r in BASIS_ATURAN_GASTRITIS
    ])
    st.dataframe(df_r_display, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Lihat Ekstraksi Aturan Pohon Keputusan (Decision Tree — Entropy)"):
        st.code(pipeline['aturan_dt_teks'], language="text")


    d4.metric("Data Uji (20%)", f"{pipeline['n_test']} Sampel")
