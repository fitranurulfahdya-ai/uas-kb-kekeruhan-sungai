"""Peringatan Dini Kekeruhan Sungai: AdaBoost + ANN + Forward Chaining + Certainty Factor.
Aplikasi Streamlit multi-halaman. Dijalankan dari folder yang sama dengan engine.py dan hasil/."""
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import FITUR, KELAS, RULES, RULE_TEKS, SARAN, cf_gabung, jalankan_sistem

BASE = os.path.dirname(os.path.abspath(__file__))


def cari(nama):
    """Cari berkas di folder hasil/, Hasil/, atau folder utama repositori (GitHub membedakan huruf besar/kecil)."""
    for d in ('hasil', 'Hasil', ''):
        p = os.path.join(BASE, d, nama)
        if os.path.exists(p):
            return p
    return os.path.join(BASE, 'hasil', nama)

st.set_page_config(page_title='Peringatan Dini Kekeruhan Sungai', page_icon='💧',
                   layout='wide', initial_sidebar_state='expanded')

WARNA = {'status_aman': '#10b981', 'status_waspada': '#f59e0b',
         'status_bahaya': '#ef4444', 'status_belum_pasti': '#64748b'}
LABEL = {'status_aman': 'AMAN', 'status_waspada': 'WASPADA',
         'status_bahaya': 'BAHAYA', 'status_belum_pasti': 'BELUM PASTI'}
IKON = {'status_aman': '🟢', 'status_waspada': '🟡', 'status_bahaya': '🔴', 'status_belum_pasti': '⚪'}
WARNA_KELAS = {'Rendah': '#10b981', 'Sedang': '#f59e0b', 'Tinggi': '#ef4444'}
NAMA_FITUR = {'tss': 'TSS (mg/L)', 'ph': 'pH', 'temp': 'Suhu (°C)',
              'ec': 'Konduktivitas (µS/cm)', 'do': 'Oksigen terlarut (mg/L)'}

# ------------------------------------------------------------------ gaya
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg, #0ea5e9 0%, #0369a1 55%, #164e63 100%);
       border-radius: 22px; padding: 2.2rem 2.4rem; color: #fff; margin-bottom: 1.4rem;
       box-shadow: 0 10px 30px rgba(3,105,161,.25);}
.hero h1 {color: #fff; font-size: 2.1rem; margin: 0 0 .4rem 0; line-height: 1.2;}
.hero p {color: #e0f2fe; font-size: 1.02rem; margin: 0; max-width: 760px;}
.chip {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
       border-radius: 999px; padding: .2rem .8rem; margin: .8rem .4rem 0 0; font-size: .82rem; color: #fff;}
.kartu {border: 1px solid rgba(128,128,128,.25); border-radius: 16px; padding: 1.1rem 1.2rem;
        background: rgba(128,128,128,.06); height: 100%;}
.kartu .angka {font-size: 1.9rem; font-weight: 700; line-height: 1.1;}
.kartu .ket {font-size: .85rem; opacity: .75; margin-top: .25rem;}
.langkah {border-left: 4px solid #0ea5e9; padding: .4rem 0 .4rem 1rem; margin-bottom: .8rem;}
.langkah b {font-size: 1.02rem;}
.banner {border-radius: 18px; padding: 1.3rem 1.5rem; color: #fff; margin-bottom: 1rem;}
.banner .judul {font-size: 1.7rem; font-weight: 800; letter-spacing: .5px;}
.banner .sub {opacity: .95; margin-top: .2rem;}
.pill {display: inline-block; border-radius: 999px; padding: .15rem .7rem; font-size: .8rem;
       font-weight: 600; color: #fff; margin-right: .3rem;}
.catatan {border-radius: 12px; padding: .8rem 1rem; background: rgba(14,165,233,.10);
          border: 1px solid rgba(14,165,233,.35); font-size: .92rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ muat artefak
@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    m = joblib.load(cari('model_adaboost_ann.joblib'))
    return m['ANN (MLP)'], m['AdaBoost']


@st.cache_data(show_spinner='Memuat data...')
def muat_data():
    d = pd.read_csv(cari('data_bersih.csv'), parse_dates=['SampleDate'])
    d['kelas'] = pd.Categorical(d['kelas'], categories=KELAS, ordered=True)
    return d


@st.cache_data
def muat_tabel(nama):
    p = cari(nama)
    return pd.read_csv(p, index_col=0) if os.path.exists(p) else None


@st.cache_data
def muat_konfig():
    with open(cari('konfigurasi.json')) as f:
        return json.load(f)


try:
    ann, ada = muat_model()
    data = muat_data()
    konfig = muat_konfig()
except Exception as e:  # tampilkan pesan ramah, bukan stack trace
    st.error('Berkas model atau data belum lengkap. Pastikan folder `hasil/` dan `data_bersih.csv` '
             'ikut diunggah ke repositori.')
    st.exception(e)
    st.stop()

tabel_eval = muat_tabel('tabel_evaluasi.csv')
tabel_cv = muat_tabel('tabel_cv.csv')
AMBANG = konfig.get('ambang_ntu', [25, 100])


def fmt_pct(x):
    return f'{x*100:.1f}%'


def banner(status, cf, saran):
    st.markdown(
        f"<div class='banner' style='background:{WARNA[status]}'>"
        f"<div class='judul'>{IKON[status]} STATUS {LABEL[status]}</div>"
        f"<div class='sub'>Tingkat keyakinan sistem (CF): <b>{cf:.0%}</b></div>"
        f"<div class='sub' style='margin-top:.6rem'>{saran}</div></div>", unsafe_allow_html=True)


def grafik_proba(proba, judul):
    df = pd.DataFrame({'Kelas': list(proba), 'Probabilitas': list(proba.values())})
    fig = px.bar(df, x='Probabilitas', y='Kelas', orientation='h', color='Kelas',
                 color_discrete_map=WARNA_KELAS, text=df['Probabilitas'].map(lambda v: f'{v:.0%}'),
                 category_orders={'Kelas': KELAS[::-1]}, title=judul)
    fig.update_layout(showlegend=False, height=230, margin=dict(l=0, r=10, t=40, b=0),
                      xaxis=dict(range=[0, 1], tickformat='.0%'))
    fig.update_traces(textposition='outside', cliponaxis=False)
    return fig


def gauge(cf, status):
    fig = go.Figure(go.Indicator(
        mode='gauge+number', value=cf * 100, number=dict(suffix='%', font=dict(size=34)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=WARNA[status]),
                   steps=[dict(range=[0, 50], color='rgba(128,128,128,.12)'),
                          dict(range=[50, 80], color='rgba(128,128,128,.20)'),
                          dict(range=[80, 100], color='rgba(128,128,128,.28)')]),
        title=dict(text='Certainty Factor')))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ------------------------------------------------------------------ navigasi
HALAMAN = ['🏠 Beranda', '🔎 Cek Kualitas Air', '📂 Analisis Massal', '📊 Jelajah Data',
           '🧪 Performa Model', '📜 Basis Pengetahuan', 'ℹ️ Tentang']
with st.sidebar:
    st.markdown('## 💧 Sungai Keruh?')
    st.caption('Klasifikasi kekeruhan dan peringatan dini untuk warga')
    hal = st.radio('Menu', HALAMAN, label_visibility='collapsed')
    st.divider()
    st.caption(f'**{len(data):,}** observasi · **{data.StationId.nunique()}** stasiun')
    st.caption('UAS Kecerdasan Buatan · Universitas Halu Oleo')


# ================================================================== BERANDA
if hal == HALAMAN[0]:
    st.markdown(
        "<div class='hero'><h1>Peringatan Dini Kekeruhan Sungai</h1>"
        "<p>Masukkan hasil pengukuran air sungai, lalu sistem mengklasifikasikan tingkat kekeruhan "
        "dan memberi saran yang mudah dipahami warga.</p>"
        "<span class='chip'>AdaBoost</span><span class='chip'>Jaringan Saraf Tiruan</span>"
        "<span class='chip'>Forward Chaining</span><span class='chip'>Certainty Factor</span></div>",
        unsafe_allow_html=True)

    acc = f1 = '-'
    if tabel_eval is not None and 'ANN (MLP)' in tabel_eval.index:
        acc = fmt_pct(tabel_eval.loc['ANN (MLP)', 'akurasi']); f1 = f"{tabel_eval.loc['ANN (MLP)', 'f1_macro']:.3f}"
    c = st.columns(4)
    for col, (angka, ket) in zip(c, [(f'{len(data):,}', 'observasi bersih'),
                                      (f'{data.StationId.nunique()}', 'stasiun pemantauan'),
                                      (acc, 'akurasi ANN (stasiun baru)'),
                                      (f1, 'F1 macro ANN')]):
        col.markdown(f"<div class='kartu'><div class='angka'>{angka}</div><div class='ket'>{ket}</div></div>",
                     unsafe_allow_html=True)

    st.write('')
    kiri, kanan = st.columns([1.2, 1])
    with kiri:
        st.subheader('Cara kerja')
        st.markdown("<div class='langkah'><b>1. Ukur</b><br>Masukkan TSS, pH, suhu, konduktivitas, dan "
                    "oksigen terlarut dari sungai.</div>"
                    "<div class='langkah'><b>2. Klasifikasi</b><br>ANN dan AdaBoost menebak kelas "
                    "kekeruhan: Rendah, Sedang, atau Tinggi.</div>"
                    "<div class='langkah'><b>3. Peringatan</b><br>18 aturan IF-THEN (forward chaining) "
                    "menggabungkan pengukuran dan hasil model, lalu certainty factor menghitung "
                    "tingkat keyakinannya.</div>", unsafe_allow_html=True)
        st.info('Mulai dari menu **🔎 Cek Kualitas Air** di sebelah kiri.')
    with kanan:
        st.subheader('Sebaran kelas di data')
        dist = data.kelas.value_counts().reindex(KELAS).reset_index()
        dist.columns = ['Kelas', 'Jumlah']
        fig = px.pie(dist, names='Kelas', values='Jumlah', hole=.55, color='Kelas', color_discrete_map=WARNA_KELAS)
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation='h', y=-0.05))
        st.plotly_chart(fig, width='stretch')
        st.caption(f'Kelas ditentukan dari turbidity: Rendah ≤ {AMBANG[0]} NTU, Sedang ≤ {AMBANG[1]} NTU, Tinggi di atasnya.')


# ================================================================== CEK KUALITAS AIR
elif hal == HALAMAN[1]:
    st.title('🔎 Cek Kualitas Air')
    st.caption('Isi hasil pengukuran, atau pilih contoh kasus untuk mencoba.')

    PRESET = {
        'Isi sendiri': dict(tss=60.0, ph=7.5, temp=25.0, ec=500.0, do=6.0),
        '🌿 Sungai jernih': dict(tss=8.0, ph=7.4, temp=22.0, ec=300.0, do=8.5),
        '🌧️ Setelah hujan deras': dict(tss=250.0, ph=8.1, temp=24.0, ec=400.0, do=7.5),
        '🏭 Dugaan pencemaran': dict(tss=300.0, ph=5.0, temp=26.0, ec=600.0, do=5.0),
        '🌫️ Agak keruh, oksigen rendah': dict(tss=70.0, ph=5.5, temp=28.0, ec=900.0, do=3.2),
    }
    pilih = st.selectbox('Contoh kasus', list(PRESET))
    v = PRESET[pilih]
    k = pilih  # kunci widget ikut berubah saat preset berganti, sehingga nilainya ikut di-reset

    a, b = st.columns(2)
    with a:
        tss = st.number_input('TSS, padatan tersuspensi (mg/L)', 0.0, 5000.0, v['tss'], 1.0, key=f'tss{k}')
        ec = st.number_input('Konduktivitas (µS/cm)', 0.0, 50000.0, v['ec'], 10.0, key=f'ec{k}')
        ph = st.slider('pH', 3.0, 11.0, v['ph'], 0.1, key=f'ph{k}')
    with b:
        temp = st.slider('Suhu air (°C)', 0.0, 40.0, v['temp'], 0.5, key=f'temp{k}')
        do = st.slider('Oksigen terlarut (mg/L)', 0.0, 20.0, v['do'], 0.1, key=f'do{k}')

    if ph < 4 or ph > 10:
        st.warning('pH di luar rentang 4 sampai 10 tidak ada di data latih, jadi prediksi model kurang dapat diandalkan.')
    if tss > data.tss.quantile(.999):
        st.warning('Nilai TSS sangat tinggi dibanding data latih. Hasil perlu dibaca hati-hati.')

    r = jalankan_sistem(ann, ada, tss, ph, temp, ec, do)
    st.write('')
    banner(r['status'], r['cf'], r['saran'])

    c1, c2, c3 = st.columns([1.15, 1.15, 1])
    with c1:
        st.plotly_chart(grafik_proba(r['proba'], 'Probabilitas ANN'), width='stretch')
    with c2:
        st.plotly_chart(grafik_proba(r['proba_ada'], 'Probabilitas AdaBoost'), width='stretch')
    with c3:
        st.plotly_chart(gauge(r['cf'], r['status']), width='stretch')

    m1, m2 = st.columns(2)
    m1.metric('Kelas menurut ANN', r['kelas_ann'])
    m2.metric('Kelas menurut AdaBoost', r['kelas_ada'])
    if r['kelas_ann'] != r['kelas_ada']:
        st.markdown("<div class='catatan'>Kedua model tidak sepakat. Ini wajar di dekat ambang kelas. "
                    "Sistem memakai probabilitas ANN untuk menghitung certainty factor.</div>", unsafe_allow_html=True)
    st.caption('Probabilitas AdaBoost cenderung datar, sehingga dipakai sebagai pembanding kelas, bukan untuk CF.')

    with st.expander('🔍 Mengapa sistem memutuskan begini? (jejak aturan)', expanded=False):
        for j in r['jejak']:
            rid = j.split(' ')[0]
            tipe, kondisi, hasil = RULE_TEKS[rid]
            st.markdown(f'**{rid}** · {kondisi} → *{hasil}*  \n<small>{j}</small>', unsafe_allow_html=True)
        if not r['jejak']:
            st.write('Tidak ada aturan yang menyala.')

    st.markdown("<div class='catatan'>⚠️ Alat bantu belajar dan pemantauan awal, bukan pengganti uji laboratorium "
                "atau keputusan resmi instansi lingkungan hidup.</div>", unsafe_allow_html=True)


# ================================================================== ANALISIS MASSAL
elif hal == HALAMAN[2]:
    st.title('📂 Analisis Massal')
    st.caption('Unggah banyak hasil pengukuran sekaligus (CSV atau Excel).')
    contoh = pd.DataFrame({'tss': [8, 250, 70, 300], 'ph': [7.4, 8.1, 5.5, 5.0], 'temp': [22, 24, 28, 26],
                           'ec': [300, 400, 900, 600], 'do': [8.5, 7.5, 3.2, 5.0]})
    st.download_button('⬇️ Unduh templat CSV', contoh.to_csv(index=False).encode(), 'templat_pengukuran.csv', 'text/csv')
    st.markdown('Kolom wajib: `tss`, `ph`, `temp`, `ec`, `do` (huruf kecil). Kolom lain, seperti nama lokasi, akan dibawa ke hasil.')

    up = st.file_uploader('Berkas pengukuran', type=['csv', 'xlsx'])
    sumber = None
    if up is not None:
        try:
            sumber = pd.read_csv(up) if up.name.lower().endswith('.csv') else pd.read_excel(up)
        except Exception as e:
            st.error(f'Berkas tidak bisa dibaca: {e}')
    elif st.toggle('Pakai contoh 4 baris dulu'):
        sumber = contoh

    if sumber is not None:
        sumber.columns = [str(c).strip().lower() for c in sumber.columns]
        kurang = [c for c in FITUR if c not in sumber.columns]
        if kurang:
            st.error(f'Kolom belum ada: {", ".join(kurang)}')
        elif len(sumber) > 5000:
            st.error('Maksimum 5.000 baris per unggahan.')
        else:
            num = sumber[FITUR].apply(pd.to_numeric, errors='coerce')
            ok = num.notna().all(axis=1)
            if (~ok).any():
                st.warning(f'{int((~ok).sum())} baris dilewati karena ada nilai kosong atau bukan angka.')
            hasil = []
            for idx, row in num[ok].iterrows():
                rr = jalankan_sistem(ann, ada, *row[FITUR].tolist())
                hasil.append(dict(idx=idx, kelas_ANN=rr['kelas_ann'], kelas_AdaBoost=rr['kelas_ada'],
                                  status=LABEL[rr['status']], CF=round(rr['cf'], 3)))
            out = sumber.loc[ok].join(pd.DataFrame(hasil).set_index('idx'))
            ringkas = out.status.value_counts().reindex(['AMAN', 'WASPADA', 'BAHAYA', 'BELUM PASTI']).fillna(0).astype(int)
            cols = st.columns(4)
            for col, (nama, jml) in zip(cols, ringkas.items()):
                col.metric(nama, int(jml))
            fig = px.bar(ringkas.reset_index(), x='status', y='count', color='status',
                         color_discrete_map={'AMAN': WARNA['status_aman'], 'WASPADA': WARNA['status_waspada'],
                                             'BAHAYA': WARNA['status_bahaya'], 'BELUM PASTI': WARNA['status_belum_pasti']})
            fig.update_layout(showlegend=False, height=280, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None)
            st.plotly_chart(fig, width='stretch')
            warna_sel = {'AMAN': 'background-color:#10b98133', 'WASPADA': 'background-color:#f59e0b33',
                         'BAHAYA': 'background-color:#ef444433', 'BELUM PASTI': 'background-color:#64748b33'}
            st.dataframe(out.style.map(lambda s: warna_sel.get(s, ''), subset=['status']), width='stretch')
            st.download_button('⬇️ Unduh hasil (CSV)', out.to_csv(index=False).encode(), 'hasil_analisis.csv', 'text/csv')


# ================================================================== JELAJAH DATA
elif hal == HALAMAN[3]:
    st.title('📊 Jelajah Data')
    st.caption('Data pemantauan kualitas air sungai SEED NSW (2007 sampai 2025) setelah dibersihkan.')
    f1, f2 = st.columns([2, 1])
    top = data.StationId.value_counts().index.tolist()
    stasiun = f1.multiselect('Stasiun (kosong = semua)', top)
    kelas_f = f2.multiselect('Kelas', KELAS, default=KELAS)
    d = data[data.kelas.isin(kelas_f)]
    if stasiun:
        d = d[d.StationId.isin(stasiun)]
    st.caption(f'{len(d):,} baris terpilih')

    t1, t2, t3, t4 = st.tabs(['Sebaran', 'Korelasi', 'Tren waktu', 'Tabel'])
    with t1:
        var = st.selectbox('Variabel', ['turbidity'] + FITUR, format_func=lambda x: NAMA_FITUR.get(x, 'Turbidity (NTU)'))
        logx = st.toggle('Skala log', value=var in ('turbidity', 'tss', 'ec'))
        fig = px.histogram(d, x=var, color='kelas', nbins=60, log_x=logx, barmode='overlay', opacity=.65,
                           color_discrete_map=WARNA_KELAS, category_orders={'kelas': KELAS})
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width='stretch')
    with t2:
        kor = d[FITUR + ['turbidity']].corr(method='spearman').round(2)
        fig = px.imshow(kor, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto')
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width='stretch')
        st.caption('Korelasi Spearman. Turbidity dipakai membuat label, jadi tidak dimasukkan sebagai fitur model.')
    with t3:
        tr = d.set_index('SampleDate').turbidity.resample('QS').median().dropna().reset_index()
        fig = px.line(tr, x='SampleDate', y='turbidity', markers=True, labels={'turbidity': 'Median turbidity (NTU)', 'SampleDate': ''})
        for y, nama in [(AMBANG[0], 'Rendah/Sedang'), (AMBANG[1], 'Sedang/Tinggi')]:
            fig.add_hline(y=y, line_dash='dot', annotation_text=f'{nama} ({y} NTU)')
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width='stretch')
    with t4:
        st.dataframe(d.head(2000), width='stretch')
        st.download_button('⬇️ Unduh data terpilih', d.to_csv(index=False).encode(), 'data_terpilih.csv', 'text/csv')


# ================================================================== PERFORMA MODEL
elif hal == HALAMAN[4]:
    st.title('🧪 Performa Model')
    st.markdown("<div class='catatan'>Data uji berisi <b>stasiun yang tidak pernah dilihat</b> saat pelatihan, "
                "jadi angka di bawah menguji kemampuan model pada sungai baru, bukan menebak sampel yang bertetangga waktu. "
                "Turbidity tidak dipakai sebagai fitur supaya tidak terjadi kebocoran data.</div>", unsafe_allow_html=True)
    st.write('')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Data uji')
        if tabel_eval is not None:
            st.dataframe(tabel_eval.style.format('{:.3f}').highlight_max(axis=0, color='#10b98144'), width='stretch')
            m = tabel_eval.reset_index().melt('model', var_name='metrik', value_name='nilai')
            fig = px.bar(m, x='metrik', y='nilai', color='model', barmode='group', range_y=[0, 1])
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None)
            st.plotly_chart(fig, width='stretch')
    with c2:
        st.subheader('Validasi silang 5-fold')
        if tabel_cv is not None:
            st.dataframe(tabel_cv, width='stretch')
        st.subheader('Kepentingan fitur (AdaBoost)')
        imp = pd.Series(ada.named_steps['m'].feature_importances_, index=[NAMA_FITUR[f] for f in FITUR]).sort_values()
        fig = px.bar(imp, orientation='h', labels={'value': 'Kepentingan', 'index': ''})
        fig.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width='stretch')
    cm = cari('confusion_matrix.png')
    if os.path.exists(cm):
        st.subheader('Confusion matrix')
        st.image(cm, width='stretch')


# ================================================================== BASIS PENGETAHUAN
elif hal == HALAMAN[5]:
    st.title('📜 Basis Pengetahuan')
    st.write('Sistem memakai **forward chaining**: aturan menyala berulang kali sampai tidak ada kesimpulan baru. '
             'Setiap kesimpulan punya **certainty factor** (CF) antara 0 dan 1.')
    baris = []
    for rid, _, concl, cfr in RULES:
        tipe, kondisi, hasil = RULE_TEKS[rid]
        baris.append({'Aturan': rid, 'Jenis': tipe, 'Kondisi': kondisi, 'Kesimpulan': hasil,
                      'CF': 'dari probabilitas ANN' if cfr is None else cfr})
    jenis = st.multiselect('Filter jenis', sorted({b['Jenis'] for b in baris}), default=sorted({b['Jenis'] for b in baris}))
    st.dataframe(pd.DataFrame(baris).query('Jenis in @jenis').astype({'CF': str}), width='stretch', hide_index=True)

    st.subheader('Kalkulator CF paralel')
    st.caption('Dua bukti yang mendukung kesimpulan yang sama digabung dengan CF = CF1 + CF2 × (1 − CF1).')
    x, y = st.columns(2)
    a = x.slider('CF bukti 1', 0.0, 1.0, 0.60, 0.01)
    b = y.slider('CF bukti 2', 0.0, 1.0, 0.70, 0.01)
    st.metric('CF gabungan', f'{cf_gabung(a, b):.3f}')
    st.caption('Menambah bukti tidak pernah menurunkan keyakinan, dan hasilnya tidak pernah melewati 1.')
    with st.expander('Ambang yang dipakai dan statusnya'):
        st.markdown('- TSS 50 mg/L, DO 4 mg/L, pH 6 sampai 9: mengacu pada baku mutu air sungai (PP No. 22 Tahun 2021), perlu diverifikasi pada lampiran.\n'
                    '- TSS 100 mg/L untuk kelas Tinggi dan seluruh nilai CF: **asumsi desain**, belum divalidasi pakar.\n'
                    f'- Ambang kelas {AMBANG[0]} dan {AMBANG[1]} NTU: **asumsi desain**, bukan baku mutu resmi.')


# ================================================================== TENTANG
else:
    st.title('ℹ️ Tentang')
    akurasi_txt = ('sekitar ' + ' dan '.join(f'{v:.0%} ({k})' for k, v in tabel_eval['akurasi'].items())) if tabel_eval is not None else 'belum tersedia'
    st.markdown(f"""
**Proyek:** UAS Kecerdasan Buatan, klasifikasi tingkat kekeruhan sungai dan peringatan warga.
**Penulis:** Fitra Nurul Fadya (E1E125009), Universitas Halu Oleo.

**Data.** SEED NSW, program SWAMP, 2007 sampai 2025. Enam parameter dipakai: turbidity, TSS, pH, suhu,
konduktivitas, dan oksigen terlarut. Nilai di bawah batas deteksi diganti setengah batasnya, nilai mustahil
secara fisik dikosongkan lalu diisi median stasiun, dan pengukuran kembar dirata-rata.

**Model.** AdaBoost (pohon keputusan kedalaman 3, 200 estimator) dan ANN/MLP (lapisan tersembunyi 32 dan 16).
Validasi silang memakai `StratifiedGroupKFold` per stasiun.

**Mesin aturan.** 18 aturan forward chaining dengan certainty factor paralel.

**Keterbatasan yang perlu diketahui**
- Data berasal dari sungai di New South Wales, Australia. Model belum diuji pada sungai di Indonesia.
- Ambang kelas dan seluruh nilai CF adalah asumsi desain.
- Akurasi data uji {akurasi_txt}, jadi sistem ini alat bantu, bukan penentu keputusan.
- Model dilatih dengan scikit-learn {konfig.get('sklearn', '?')}.
""")
