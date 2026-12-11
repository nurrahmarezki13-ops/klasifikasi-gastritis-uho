import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB, CategoricalNB
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FITUR_PREDIKTOR = [
    'riwayat_maag',
    'pola_makan',
    'makanan_iritatif',
    'kafein_soda',
    'tingkat_stres',
    'obat_oains'
]

KOLOM_GEJALA_KLINIS = [
    'nyeri_ulu_hati',
    'mual_kembung',
    'cepat_kenyang',
    'asam_kerongkongan',
    'muntah_nyeri'
]

LABEL_MAP = {0: 'Risiko Rendah', 1: 'Risiko Sedang', 2: 'Risiko Tinggi'}
PETA_CF_USER = {0: 0.0, 1: 0.4, 2: 0.7, 3: 1.0}

ATURAN_FAKTA_ANTARA = [
    {
        'id': 'FA1',
        'fakta_hasil': 'kerentanan_mukosa_tinggi',
        'deskripsi': 'Kerentanan mukosa lambung akibat riwayat diagnosis/gejala maag berulang',
        'kondisi': lambda f: f['riwayat_maag'] == 3,
        'cf_user_func': lambda f: PETA_CF_USER[f['riwayat_maag']],
        'cf_pakar': 0.90,
        'sumber': 'Sembiring et al. (2026) & Korelasi Empiris UHO (r=0.60)'
    },
    {
        'id': 'FA2',
        'fakta_hasil': 'pemicu_pola_makan_iritatif',
        'deskripsi': 'Iritasi mukosa akibat keterlambatan jadwal makan & makanan pedas/asam',
        'kondisi': lambda f: f['pola_makan'] >= 2 or f['makanan_iritatif'] >= 2,
        'cf_user_func': lambda f: max(PETA_CF_USER[f['pola_makan']], PETA_CF_USER[f['makanan_iritatif']]),
        'cf_pakar': 0.75,
        'sumber': 'Fitriani et al. (2025) - Proporsi Kejadian 69,57% di Kendari'
    },
    {
        'id': 'FA3',
        'fakta_hasil': 'pemicu_psikogenik_kafein',
        'deskripsi': 'Hipersekresi asam lambung akibat stres akademik & konsumsi kafein/soda',
        'kondisi': lambda f: f['kafein_soda'] >= 2 or f['tingkat_stres'] >= 2,
        'cf_user_func': lambda f: max(PETA_CF_USER[f['kafein_soda']], PETA_CF_USER[f['tingkat_stres']]),
        'cf_pakar': 0.85,
        'sumber': 'Fitriani et al. (2025) - Kopi 80,86% & Stres 87,5% di Kendari'
    },
    {
        'id': 'FA4',
        'fakta_hasil': 'pemicu_obat_oains',
        'deskripsi': 'Risiko erosi lapisan lambung akibat konsumsi obat pereda nyeri (OAINS) tanpa resep',
        'kondisi': lambda f: f['obat_oains'] >= 2,
        'cf_user_func': lambda f: PETA_CF_USER[f['obat_oains']],
        'cf_pakar': 0.82,
        'sumber': 'Kemenkes RI (2017) & Korelasi Empiris UHO (r=0.41)'
    }
]

BASIS_ATURAN_GASTRITIS = [
    {
        'id': 'R1',
        'nama': 'Gastritis Berulang dengan Kerentanan Mukosa & Pola Makan Buruk',
        'kondisi': lambda wm: wm['prediksi_risiko'] == 2 and 'kerentanan_mukosa_tinggi' in wm['fakta_antara'] and 'pemicu_pola_makan_iritatif' in wm['fakta_antara'],
        'sumber_fa': ['kerentanan_mukosa_tinggi', 'pemicu_pola_makan_iritatif'],
        'rekomendasi': 'Segera periksakan kondisi lambung ke klinik/puskesmas kampus; terapkan jadwal makan ketat porsi kecil tapi sering (5-6 kali/hari) dan hindari makanan pedas/asam.',
        'cf_pakar': 0.92,
        'referensi': 'Sembiring et al. (2026) & Fitriani et al. (2025)'
    },
    {
        'id': 'R2',
        'nama': 'Risiko Tinggi Akibat Kerentanan Mukosa & Iritasi Obat OAINS',
        'kondisi': lambda wm: wm['prediksi_risiko'] == 2 and 'kerentanan_mukosa_tinggi' in wm['fakta_antara'] and 'pemicu_obat_oains' in wm['fakta_antara'],
        'sumber_fa': ['kerentanan_mukosa_tinggi', 'pemicu_obat_oains'],
        'rekomendasi': 'Hentikan konsumsi obat pereda nyeri tanpa resep saat perut kosong; konsultasikan terapi pelindung mukosa lambung ke dokter.',
        'cf_pakar': 0.90,
        'referensi': 'Kemenkes RI (2017) & Azmi et al. (2025)'
    },
    {
        'id': 'R3',
        'nama': 'Gastritis Pemicu Obat Pereda Nyeri (OAINS)',
        'kondisi': lambda wm: wm['prediksi_risiko'] >= 1 and 'pemicu_obat_oains' in wm['fakta_antara'],
        'sumber_fa': ['pemicu_obat_oains'],
        'rekomendasi': 'Hindari konsumsi Asam Mefenamat/Ibuprofen sebelum makan; konsultasikan alternatif analgesik yang aman bagi lambung dengan apoteker/dokter.',
        'cf_pakar': 0.85,
        'referensi': 'Suwindiri (2021) & Korelasi UHO (r=0.41)'
    },
    {
        'id': 'R4',
        'nama': 'Dispepsia Fungsional Akibat Telat Makan & Makanan Iritatif',
        'kondisi': lambda wm: wm['prediksi_risiko'] >= 1 and 'pemicu_pola_makan_iritatif' in wm['fakta_antara'],
        'sumber_fa': ['pemicu_pola_makan_iritatif'],
        'rekomendasi': 'Atur alarm jadwal makan utama (sarapan sebelum pukul 09.00 WITA) dan ganti menu pedas/gorengan kos dengan makanan berkuah bening.',
        'cf_pakar': 0.80,
        'referensi': 'Fitriani et al. (2025) & Taufandas et al. (2023)'
    },
    {
        'id': 'R5',
        'nama': 'Gastritis Pemicu Kafein & Stres Tugas Kuliah',
        'kondisi': lambda wm: wm['prediksi_risiko'] >= 1 and 'pemicu_psikogenik_kafein' in wm['fakta_antara'],
        'sumber_fa': ['pemicu_psikogenik_kafein'],
        'rekomendasi': 'Batasi kopi/minuman bersoda maksimal 1 gelas setelah makan (batas aman kafein 100-200 mg/hari) dan kelola stres akademik dengan manajemen waktu belajar.',
        'cf_pakar': 0.84,
        'referensi': 'Fitriani et al. (2025) - Kopi 80,86% & Stres 87,5%'
    },
    {
        'id': 'R6',
        'nama': 'Risiko Kambuh pada Mahasiswa dengan Riwayat Maag',
        'kondisi': lambda wm: wm['prediksi_risiko'] >= 1 and 'kerentanan_mukosa_tinggi' in wm['fakta_antara'],
        'sumber_fa': ['kerentanan_mukosa_tinggi'],
        'rekomendasi': 'Karena memiliki riwayat maag, hindari menunda jam makan lebih dari 2 jam dan sediakan obat antasida sebagai pertolongan pertama di kos.',
        'cf_pakar': 0.86,
        'referensi': 'Azmi et al. (2025) & Sembiring et al. (2026)'
    },
    {
        'id': 'R7',
        'nama': 'Peringatan Dini Kebiasaan Makan Anak Kos (Risiko Rendah)',
        'kondisi': lambda wm: wm['prediksi_risiko'] == 0 and (wm['pola_makan'] >= 1 or wm['makanan_iritatif'] >= 1 or wm['kafein_soda'] >= 1),
        'sumber_fa': [],
        'rekomendasi': 'Kondisi gejala masih ringan, namun segera perbaiki keteraturan makan dan sediakan camilan sehat (biskuit gandum/pisang) di kos untuk mencegah perut kosong.',
        'cf_pakar': 0.75,
        'referensi': 'Taufandas et al. (2023)'
    },
    {
        'id': 'R8',
        'nama': 'Pola Hidup Sehat & Lambung Terkontrol',
        'kondisi': lambda wm: wm['prediksi_risiko'] == 0 and len(wm['fakta_antara']) == 0 and wm['pola_makan'] == 0,
        'sumber_fa': [],
        'rekomendasi': 'Pertahankan pola makan teratur 3 kali sehari, hidrasi yang cukup, dan manajemen stres yang baik selama menjalani perkuliahan.',
        'cf_pakar': 0.90,
        'referensi': 'Fitriani et al. (2025)'
    },
    {
        'id': 'R9',
        'nama': 'Edukasi Pencegahan Umum Gastritis (Fallback)',
        'kondisi': lambda wm: True,
        'sumber_fa': [],
        'rekomendasi': 'Jaga keteraturan jam makan pagi, siang, dan malam serta hindari konsumsi makanan terlalu pedas atau kopi saat perut kosong.',
        'cf_pakar': 0.70,
        'referensi': 'Kemenkes RI (2017)'
    }
]

def _konversi_riwayat(val):
    t = str(val).strip().lower()
    return 3 if t.startswith('ya') else 0

def _konversi_likert(val):
    t = str(val).strip().lower()
    if any(k in t for k in ['tidak pernah', 'jarang', 'sangat teratur', 'teratur', 'rendah']) and 'tidak teratur' not in t and 'kurang teratur' not in t:
        return 0
    elif any(k in t for k in ['kadang', 'kurang teratur']):
        return 1
    elif any(k in t for k in ['sangat sering', 'sangat tidak teratur']):
        return 3
    elif any(k in t for k in ['sering', 'tidak teratur', 'tinggi']):
        return 2
    return 0

def _label_keparahan_gejala(skor):
    if skor <= 3:
        return 0
    elif skor <= 7:
        return 1
    else:
        return 2

def load_and_train_pipeline(csv_path='data_gastritis_uho.csv', pkl_path='model_terbaik_gastritis.pkl'):
    df_raw = pd.read_csv(csv_path, sep=';', on_bad_lines='skip')

    if df_raw.shape[1] >= 17:
        col_fakultas = df_raw.columns[3]
        col_jk = df_raw.columns[4]
        col_domisili = df_raw.columns[5]
        cols_11_fitur = list(df_raw.columns[6:17])
    else:
        col_fakultas = df_raw.columns[1]
        col_jk = df_raw.columns[2]
        col_domisili = df_raw.columns[3]
        cols_11_fitur = list(df_raw.columns[4:15])

    df_anonim = df_raw[[col_fakultas, col_jk, col_domisili] + cols_11_fitur].copy()
    df_no_na = df_anonim.dropna(axis=0, how='any').reset_index(drop=True)
    df_clean = df_no_na.drop_duplicates().reset_index(drop=True)
    df_rantau = df_clean[df_clean[col_domisili].astype(str).str.contains('Rantau', case=False, na=False)].reset_index(drop=True)

    data_kuesioner = df_rantau[cols_11_fitur].copy()
    semua_kolom = [
        'riwayat_maag', 'nyeri_ulu_hati', 'mual_kembung', 'cepat_kenyang',
        'asam_kerongkongan', 'muntah_nyeri', 'pola_makan', 'makanan_iritatif',
        'kafein_soda', 'tingkat_stres', 'obat_oains'
    ]
    data_kuesioner.columns = semua_kolom

    df_numerik = pd.DataFrame()
    df_numerik['riwayat_maag'] = data_kuesioner['riwayat_maag'].apply(_konversi_riwayat)
    for col in semua_kolom[1:]:
        df_numerik[col] = data_kuesioner[col].apply(_konversi_likert)

    df_numerik['skor_gejala'] = df_numerik[KOLOM_GEJALA_KLINIS].sum(axis=1)
    df_numerik['risiko_gastritis'] = df_numerik['skor_gejala'].apply(_label_keparahan_gejala)

    kode_kelas = [0, 1, 2]
    distribusi = df_numerik['risiko_gastritis'].value_counts().reindex(kode_kelas, fill_value=0)
    persentase = (distribusi / len(df_numerik)) * 100
    df_ringkasan = pd.DataFrame({
        'Kode Kelas': kode_kelas,
        'Kategori Risiko': [LABEL_MAP[i] for i in kode_kelas],
        'Rentang Skor Gejala (0-15)': ['0 - 3', '4 - 7', '8 - 15'],
        'Jumlah Mahasiswa': distribusi.values,
        'Persentase (%)': [round(float(p), 2) for p in persentase.values]
    })

    X = df_numerik[FITUR_PREDIKTOR]
    y = df_numerik['risiko_gastritis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    daftar_model = {
        'Gaussian Naive Bayes': GaussianNB(),
        'Multinomial Naive Bayes': MultinomialNB(),
        'Decision Tree (Entropy)': DecisionTreeClassifier(criterion='entropy', max_depth=4, min_samples_leaf=5, random_state=42)
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    hasil_evaluasi = []
    prediksi_uji = {}
    model_terlatih = {}
    cm_dict = {}

    for nama, clf in daftar_model.items():
        cv_scores = cross_val_score(clf, X_train, y_train, cv=skf, scoring='f1_macro')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        model_terlatih[nama] = clf
        prediksi_uji[nama] = y_pred
        cm_dict[nama] = confusion_matrix(y_test, y_pred)

        hasil_evaluasi.append({
            'Algoritma': nama,
            'CV F1-Macro (Mean)': round(float(cv_scores.mean()), 4),
            'CV F1-Macro (Std)': round(float(cv_scores.std()), 4),
            'Accuracy Uji (%)': round(float(accuracy_score(y_test, y_pred) * 100), 2),
            'Precision Macro': round(float(precision_score(y_test, y_pred, average='macro', zero_division=0)), 4),
            'Recall Macro': round(float(recall_score(y_test, y_pred, average='macro', zero_division=0)), 4),
            'F1-Score Macro': round(float(f1_score(y_test, y_pred, average='macro', zero_division=0)), 4)
        })

    df_evaluasi = pd.DataFrame(hasil_evaluasi)

    overfit_rows = []
    for nama, clf in model_terlatih.items():
        acc_train = round(float(accuracy_score(y_train, clf.predict(X_train)) * 100), 2)
        acc_test = round(float(accuracy_score(y_test, clf.predict(X_test)) * 100), 2)
        overfit_rows.append({
            'Algoritma': nama,
            'Accuracy Latih (%)': acc_train,
            'Accuracy Uji (%)': acc_test,
            'Selisih Gap (%)': round(abs(acc_train - acc_test), 2)
        })
    cnb = CategoricalNB(alpha=1.0)
    cnb.fit(X_train, y_train)
    tr_cnb = round(float(accuracy_score(y_train, cnb.predict(X_train)) * 100), 2)
    ts_cnb = round(float(accuracy_score(y_test, cnb.predict(X_test)) * 100), 2)
    overfit_rows.append({
        'Algoritma': 'Categorical NB (Laplace)',
        'Accuracy Latih (%)': tr_cnb,
        'Accuracy Uji (%)': ts_cnb,
        'Selisih Gap (%)': round(abs(tr_cnb - ts_cnb), 2)
    })
    df_overfitting = pd.DataFrame(overfit_rows)

    kedalaman = list(range(1, 11))
    skor_latih_dt, skor_uji_dt = [], []
    for d in kedalaman:
        dt_temp = DecisionTreeClassifier(criterion='entropy', max_depth=d, min_samples_leaf=5, random_state=42)
        dt_temp.fit(X_train, y_train)
        skor_latih_dt.append(round(float(accuracy_score(y_train, dt_temp.predict(X_train)) * 100), 2))
        skor_uji_dt.append(round(float(accuracy_score(y_test, dt_temp.predict(X_test)) * 100), 2))

    dt_model = model_terlatih['Decision Tree (Entropy)']
    df_importance = pd.DataFrame({
        'Fitur': FITUR_PREDIKTOR,
        'Importance': dt_model.feature_importances_
    }).sort_values(by='Importance', ascending=True)

    aturan_dt_teks = export_text(dt_model, feature_names=FITUR_PREDIKTOR)

    fairness_rows = []
    jk_test = df_rantau.loc[X_test.index, col_jk]
    for gender in jk_test.unique():
        mask = (jk_test == gender)
        acc_g = round(float(accuracy_score(y_test[mask], prediksi_uji['Gaussian Naive Bayes'][mask]) * 100), 2)
        f1_g = round(float(f1_score(y_test[mask], prediksi_uji['Gaussian Naive Bayes'][mask], average='macro')), 4)
        fairness_rows.append({
            'Kelompok Gender': str(gender).strip(),
            'Jumlah Sampel Uji': int(mask.sum()),
            'Accuracy (%)': acc_g,
            'F1-Score Macro': f1_g
        })
    df_fairness = pd.DataFrame(fairness_rows)

    idx_terbaik = df_evaluasi['F1-Score Macro'].idxmax()
    nama_model_terbaik = df_evaluasi.loc[idx_terbaik, 'Algoritma']

    if os.path.exists(pkl_path):
        model_terbaik = joblib.load(pkl_path)
    else:
        model_terbaik = model_terlatih[nama_model_terbaik]

    return {
        'total_raw': len(df_raw),
        'total_clean': len(df_clean),
        'total_rantau': len(df_rantau),
        'n_train': len(X_train),
        'n_test': len(X_test),
        'df_ringkasan': df_ringkasan,
        'df_evaluasi': df_evaluasi,
        'df_overfitting': df_overfitting,
        'kurva_dt': {'depth': kedalaman, 'train': skor_latih_dt, 'test': skor_uji_dt},
        'cm_dict': cm_dict,
        'df_importance': df_importance,
        'aturan_dt_teks': aturan_dt_teks,
        'df_fairness': df_fairness,
        'nama_model_terbaik': nama_model_terbaik,
        'model_terbaik': model_terbaik
    }

def diagnosis_gastritis_hybrid(model_ml, input_user):
    df_in = pd.DataFrame([input_user])[FITUR_PREDIKTOR]
    kelas_pred = int(model_ml.predict(df_in)[0])
    probabilitas = model_ml.predict_proba(df_in)[0]
    cf_ml = float(np.max(probabilitas))

    working_memory = input_user.copy()
    working_memory['prediksi_risiko'] = kelas_pred
    working_memory['fakta_antara'] = {}

    jejak_chaining = []
    for fa in ATURAN_FAKTA_ANTARA:
        if fa['kondisi'](working_memory):
            cf_u = fa['cf_user_func'](working_memory)
            cf_fa = round(cf_u * fa['cf_pakar'], 4)
            working_memory['fakta_antara'][fa['fakta_hasil']] = cf_fa
            jejak_chaining.append({
                'id': fa['id'],
                'fakta': fa['fakta_hasil'],
                'deskripsi': fa['deskripsi'],
                'cf_user': cf_u,
                'cf_pakar': fa['cf_pakar'],
                'cf_hasil': cf_fa,
                'sumber': fa['sumber']
            })

    aturan_aktif = []
    for aturan in BASIS_ATURAN_GASTRITIS:
        if aturan['kondisi'](working_memory):
            if aturan['id'] == 'R9' and len(aturan_aktif) > 0:
                continue
            if len(aturan['sumber_fa']) > 0:
                cf_premis_fa = min([working_memory['fakta_antara'][k] for k in aturan['sumber_fa']])
                cf_evidence = round((cf_premis_fa + cf_ml) / 2.0, 4)
            else:
                skor_aktif = [PETA_CF_USER[input_user[k]] for k in FITUR_PREDIKTOR if input_user[k] > 0]
                cf_u_avg = np.mean(skor_aktif) if len(skor_aktif) > 0 else 0.8
                cf_evidence = round((cf_u_avg + cf_ml) / 2.0, 4)
            cf_hasil = round(cf_evidence * aturan['cf_pakar'], 4)
            aturan_aktif.append({
                'id': aturan['id'],
                'nama': aturan['nama'],
                'rekomendasi': aturan['rekomendasi'],
                'cf_evidence': cf_evidence,
                'cf_pakar': aturan['cf_pakar'],
                'cf_hasil': cf_hasil,
                'referensi': aturan['referensi']
            })

    cf_gabungan = aturan_aktif[0]['cf_hasil']
    for i in range(1, len(aturan_aktif)):

        cf_gabungan = aturan_aktif[0]['cf_hasil']
    for i in range(1, len(aturan_aktif)):
        cf_gabungan = cf_gabungan + aturan_aktif[i]['cf_hasil'] * (1 - cf_gabungan)

    return {
        'kelas': kelas_pred,
        'label': LABEL_MAP[kelas_pred],
        'probabilitas': probabilitas,
        'keyakinan_ml': round(cf_ml * 100, 2),
        'fakta_antara': jejak_chaining,
        'aturan_aktif': aturan_aktif,
        'cf_gabungan': round(cf_gabungan * 100, 2)
    }


