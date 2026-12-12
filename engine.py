"""Mesin aturan (Forward Chaining + Certainty Factor) untuk peringatan kekeruhan sungai.
Dipakai bersama oleh notebook Colab dan aplikasi Streamlit supaya hasilnya identik."""
import numpy as np

FITUR = ['tss', 'ph', 'temp', 'ec', 'do']
KELAS = ['Rendah', 'Sedang', 'Tinggi']

# id, kondisi (fungsi fakta -> bool), kesimpulan, CF pakar (None = pakai probabilitas model)
RULES = [
 ('R1',  lambda f: f['tss'] > 100,                                  'tss_tinggi',          0.85),
 ('R2',  lambda f: 50 < f['tss'] <= 100,                            'tss_sedang',          0.70),
 ('R3',  lambda f: f['ph'] < 6 or f['ph'] > 9,                      'ph_tidak_normal',     0.90),
 ('R4',  lambda f: f['do'] < 4,                                     'oksigen_rendah',      0.75),
 ('R5',  lambda f: f['p']['Tinggi'] >= 0.5,                         'model_tinggi',        None),
 ('R6',  lambda f: f['p']['Sedang'] >= 0.5,                         'model_sedang',        None),
 ('R7',  lambda f: f['p']['Rendah'] >= 0.5,                         'model_rendah',        None),
 ('R8',  lambda f: 'tss_tinggi' in f['_set'] and 'model_tinggi' in f['_set'],     'sungai_sangat_keruh', 0.90),
 ('R9',  lambda f: 'tss_tinggi' in f['_set'] and 'ph_tidak_normal' in f['_set'],  'indikasi_pencemaran', 0.80),
 ('R10', lambda f: 'model_sedang' in f['_set'] and ('tss_sedang' in f['_set'] or 'tss_tinggi' in f['_set']), 'sungai_keruh', 0.70),
 ('R11', lambda f: 'sungai_sangat_keruh' in f['_set'] or 'indikasi_pencemaran' in f['_set'], 'status_bahaya', 0.85),
 ('R12', lambda f: 'model_tinggi' in f['_set'],                                  'status_bahaya',       0.60),
 ('R13', lambda f: 'sungai_keruh' in f['_set'] or ('model_sedang' in f['_set'] and 'oksigen_rendah' in f['_set']), 'status_waspada', 0.70),
 ('R14', lambda f: 'model_rendah' in f['_set'] and not ({'tss_tinggi', 'tss_sedang', 'ph_tidak_normal'} & f['_set']),  'status_aman', 0.80),
 ('R15', lambda f: 'ph_tidak_normal' in f['_set'],                                'status_waspada',      0.70),
 ('R16', lambda f: 'oksigen_rendah' in f['_set'],                                 'status_waspada',      0.60),
 ('R17', lambda f: 'tss_sedang' in f['_set'],                                     'status_waspada',      0.55),
 ('R18', lambda f: 'model_sedang' in f['_set'],                                   'status_waspada',      0.60),
]

# Penjelasan aturan dalam bahasa manusia (untuk halaman Basis Pengetahuan)
RULE_TEKS = {
 'R1':  ('Fakta pengukuran', 'JIKA TSS > 100 mg/L', 'TSS tinggi'),
 'R2':  ('Fakta pengukuran', 'JIKA 50 < TSS ≤ 100 mg/L', 'TSS sedang'),
 'R3':  ('Fakta pengukuran', 'JIKA pH < 6 atau pH > 9', 'pH tidak normal'),
 'R4':  ('Fakta pengukuran', 'JIKA oksigen terlarut < 4 mg/L', 'Oksigen rendah'),
 'R5':  ('Keluaran model', 'JIKA probabilitas ANN kelas Tinggi ≥ 0,5', 'Model: kekeruhan tinggi'),
 'R6':  ('Keluaran model', 'JIKA probabilitas ANN kelas Sedang ≥ 0,5', 'Model: kekeruhan sedang'),
 'R7':  ('Keluaran model', 'JIKA probabilitas ANN kelas Rendah ≥ 0,5', 'Model: kekeruhan rendah'),
 'R8':  ('Penalaran gabungan', 'JIKA TSS tinggi DAN model menyatakan tinggi', 'Sungai sangat keruh'),
 'R9':  ('Penalaran gabungan', 'JIKA TSS tinggi DAN pH tidak normal', 'Indikasi pencemaran'),
 'R10': ('Penalaran gabungan', 'JIKA model sedang DAN (TSS sedang ATAU TSS tinggi)', 'Sungai keruh'),
 'R11': ('Status akhir', 'JIKA sungai sangat keruh ATAU ada indikasi pencemaran', 'STATUS BAHAYA'),
 'R12': ('Status akhir', 'JIKA model menyatakan tinggi', 'STATUS BAHAYA'),
 'R13': ('Status akhir', 'JIKA sungai keruh ATAU (model sedang DAN oksigen rendah)', 'STATUS WASPADA'),
 'R14': ('Status akhir', 'JIKA model rendah DAN tidak ada TSS sedang/tinggi maupun pH tidak normal', 'STATUS AMAN'),
 'R15': ('Penutup celah', 'JIKA pH tidak normal', 'STATUS WASPADA'),
 'R16': ('Penutup celah', 'JIKA oksigen rendah', 'STATUS WASPADA'),
 'R17': ('Penutup celah', 'JIKA TSS sedang', 'STATUS WASPADA'),
 'R18': ('Penutup celah', 'JIKA model menyatakan sedang', 'STATUS WASPADA'),
}

SARAN = {
 'status_bahaya':  'BAHAYA: hindari penggunaan air sungai untuk mandi, minum, dan memasak. Laporkan ke dinas lingkungan hidup setempat.',
 'status_waspada': 'WASPADA: air cukup keruh. Endapkan dan saring sebelum dipakai, jangan diminum langsung.',
 'status_aman':    'AMAN: kekeruhan rendah. Tetap pantau, terutama setelah hujan deras.',
 'status_belum_pasti': 'BELUM PASTI: tidak ada aturan yang cukup meyakinkan. Perlakukan sebagai waspada dan ukur ulang.',
}


def cf_gabung(a, b):
    """CF paralel: dua bukti mendukung kesimpulan yang sama."""
    return a + b * (1 - a)


def forward_chaining(f):
    f = dict(f); f['_set'] = set(); cf = {}; jejak = []; fired = set(); berubah = True
    while berubah:                                  # ulangi sampai tidak ada aturan baru yang menyala
        berubah = False
        for rid, cond, concl, cfr in RULES:
            if rid in fired or not cond(f):
                continue
            fired.add(rid); berubah = True
            nilai = cfr if cfr is not None else max(f['p'].values())
            cf[concl] = cf_gabung(cf[concl], nilai) if concl in cf else nilai
            f['_set'].add(concl); jejak.append(f'{rid} -> {concl} (CF={cf[concl]:.2f})')
    return cf, jejak


def keputusan(cf):
    for s in ['status_bahaya', 'status_waspada', 'status_aman']:   # prioritas: yang paling berisiko dulu
        if s in cf:
            return s, cf[s]
    return 'status_belum_pasti', 0.0


def jalankan_sistem(ann, ada, tss, ph, temp, ec, do):
    """Satu pintu masuk untuk aplikasi: model ML + mesin aturan."""
    x = np.array([[tss, ph, temp, ec, do]], dtype=float)
    proba = {str(k): float(v) for k, v in zip(ann.classes_, ann.predict_proba(x)[0])}
    proba_ada = {str(k): float(v) for k, v in zip(ada.classes_, ada.predict_proba(x)[0])}
    kelas_ann = max(proba, key=proba.get); kelas_ada = str(ada.predict(x)[0])
    fakta = dict(tss=tss, ph=ph, temp=temp, ec=ec, do=do, p=proba)
    cf, jejak = forward_chaining(fakta)
    status, cfs = keputusan(cf)
    return dict(kelas_ann=kelas_ann, kelas_ada=kelas_ada, proba=proba, proba_ada=proba_ada,
                status=status, cf=cfs, cf_semua=cf, jejak=jejak, saran=SARAN[status])
