import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CardioScope · Prediksi Risiko Serangan Jantung",
                   page_icon="🫀", layout="wide")

# ------------------------------------------------------------------ palet neon
BG, PANEL, TXT, DIM = "#070B1A", "#111833", "#E8EBF7", "#9AA3C7"
CYAN, VIOLET, PINK, AMBER, LIME = "#22D3EE", "#A78BFA", "#F472B6", "#FBBF24", "#A3E635"
WARNA_KELAS = {"Risiko tinggi": PINK, "Risiko rendah": CYAN}
WARNA_MODEL = {"Decision Tree": AMBER, "Random Forest": CYAN, "KNN": VIOLET}

NUM_ALL = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CAT_ALL = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
NAMA = {
    "age": "Usia", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada", "trtbps": "Tekanan darah istirahat",
    "chol": "Kolesterol", "fbs": "Gula darah puasa > 120", "restecg": "Hasil EKG istirahat",
    "thalachh": "Detak jantung maksimum", "exng": "Angina akibat olahraga", "oldpeak": "Depresi segmen ST",
    "slp": "Kemiringan segmen ST", "caa": "Pembuluh darah utama", "thall": "Hasil tes thalium",
}
SATUAN = {"thalachh": "bpm", "chol": "mg/dl", "oldpeak": "", "age": "tahun", "trtbps": "mmHg"}
BANTUAN = {
    "caa": "Jumlah pembuluh darah utama yang terlihat pada fluoroskopi.",
    "thall": "Kode hasil tes thalium pada dataset.",
    "thalachh": "Detak jantung maksimum yang dicapai saat tes.",
    "oldpeak": "Depresi segmen ST akibat olahraga dibanding saat istirahat.",
    "cp": "Kode tipe nyeri dada pada dataset.",
    "exng": "Apakah pasien mengalami angina yang dipicu olahraga.",
    "chol": "Kadar kolesterol serum.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400..800&family=Manrope:wght@400..800&family=JetBrains+Mono:wght@500;700&display=swap');
@property --n { syntax: '<integer>'; initial-value: 0; inherits: false; }
html, body, .stApp, p, label, li, input, button, textarea { font-family: 'Manrope', sans-serif !important; }
.stApp { background: #070B1A; }
.block-container { max-width: 1300px; padding-top: 2rem; padding-bottom: 5rem; position: relative; z-index: 1; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
h1, h2, h3 { font-family: 'Sora', sans-serif !important; }

/* aurora bergerak di latar */
.aurora { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.aurora span { position: absolute; border-radius: 50%; filter: blur(90px); opacity: .45; }
.aurora .a1 { width: 620px; height: 620px; background: #22D3EE; left: -160px; top: -180px; animation: drift1 18s ease-in-out infinite alternate; }
.aurora .a2 { width: 560px; height: 560px; background: #A78BFA; right: -140px; top: 120px; animation: drift2 22s ease-in-out infinite alternate; }
.aurora .a3 { width: 520px; height: 520px; background: #F472B6; left: 35%; bottom: -260px; opacity: .3; animation: drift3 26s ease-in-out infinite alternate; }
.aurora .grid { position: absolute; inset: 0; opacity: .5;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 56px 56px; }
@keyframes drift1 { to { transform: translate(180px, 140px) scale(1.15); } }
@keyframes drift2 { to { transform: translate(-200px, 160px) scale(.9); } }
@keyframes drift3 { to { transform: translate(-160px, -120px) scale(1.2); } }

/* kaca */
.glass, [class*="st-key-kartu"] { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.11);
  border-radius: 26px; backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 20px 60px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.08); }
[class*="st-key-kartu"] { padding: 20px 18px !important; }
.grad { background: linear-gradient(90deg, #22D3EE, #A78BFA 50%, #F472B6); -webkit-background-clip: text; background-clip: text; color: transparent; }

/* hero */
.hero { display: grid; grid-template-columns: 1.05fr 1fr; gap: 34px; align-items: center; margin: 6px 0 26px; }
.badge { display: inline-flex; align-items: center; gap: 10px; font-family: 'JetBrains Mono', monospace; font-size: .8rem; letter-spacing: 2px;
  color: #22D3EE; border: 1px solid rgba(34,211,238,.4); background: rgba(34,211,238,.08); border-radius: 999px; padding: 6px 14px; }
.badge i { width: 8px; height: 8px; border-radius: 50%; background: #A3E635; box-shadow: 0 0 12px #A3E635; animation: blink 1.4s infinite; }
@keyframes blink { 50% { opacity: .25; } }
.hero .t { font-family: 'Sora', sans-serif; font-size: 3.7rem; font-weight: 800; line-height: 1.02; color: #E8EBF7; letter-spacing: -2px; margin: 18px 0 16px; }
.hero .s { color: #9AA3C7; font-size: 1.12rem; line-height: 1.7; max-width: 560px; }
.team { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
.team span { font-size: .85rem; color: #C9CFE6; border: 1px solid rgba(255,255,255,.14); border-radius: 999px; padding: 5px 13px; background: rgba(255,255,255,.04); }
.monitor { padding: 22px 24px 18px; position: relative; overflow: hidden; }
.mon-top { display: flex; justify-content: space-between; align-items: center; font-family: 'JetBrains Mono', monospace; font-size: .78rem; color: #9AA3C7; letter-spacing: 1.5px; }
.mon-top b { color: #A3E635; font-weight: 700; }
.screen { position: relative; height: 170px; margin: 14px 0 16px; border-radius: 16px; overflow: hidden;
  background: rgba(3,6,18,.75); border: 1px solid rgba(34,211,238,.18);
  background-image: linear-gradient(rgba(34,211,238,.07) 1px, transparent 1px), linear-gradient(90deg, rgba(34,211,238,.07) 1px, transparent 1px);
  background-size: 22px 22px; }
.ecg { position: absolute; left: 0; top: 0; width: 200%; height: 100%; animation: scroll var(--spd, 3s) linear infinite; }
.ecg path { fill: none; stroke: var(--clr, #22D3EE); stroke-width: 3; stroke-linejoin: round; filter: drop-shadow(0 0 6px var(--clr, #22D3EE)); }
@keyframes scroll { to { transform: translateX(-50%); } }
.heart { position: absolute; right: 18px; top: 14px; width: 54px; animation: beat var(--spd, 1s) ease-in-out infinite; filter: drop-shadow(0 0 14px var(--clr, #F472B6)); }
@keyframes beat { 0%,100% { transform: scale(1); } 12% { transform: scale(1.18); } 24% { transform: scale(1); } 36% { transform: scale(1.1); } }
.vitals { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.vital { border-radius: 16px; padding: 12px 14px; background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08); }
.vital .k { font-family: 'JetBrains Mono', monospace; font-size: .7rem; letter-spacing: 1.5px; color: #9AA3C7; }
.vital .v { font-family: 'Sora', sans-serif; font-size: 1.9rem; font-weight: 800; color: #E8EBF7; line-height: 1.1; margin-top: 4px; }
.count { animation: count 1.6s cubic-bezier(.2,.8,.2,1) forwards; counter-reset: n var(--n); }
.count::after { content: counter(n); }
@keyframes count { from { --n: 0; } to { --n: var(--to); } }

/* tabs: kontrol segmen kaca */
[data-baseweb="tab-list"], [role="tablist"] { gap: 6px; padding: 6px; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.1);
  border-radius: 999px; width: fit-content; border-bottom: 1px solid rgba(255,255,255,.1) !important; box-shadow: none !important; flex-wrap: wrap; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator { display: none !important; }
button[data-baseweb="tab"], [role="tab"] { border-radius: 999px !important; padding: 10px 22px !important; background: transparent; border: none !important; transition: all .25s ease; cursor: pointer; }
button[data-baseweb="tab"] p, [role="tab"] p { font-family: 'Sora', sans-serif !important; font-weight: 600; font-size: .98rem; color: #9AA3C7 !important; }
button[data-baseweb="tab"]:hover p, [role="tab"]:hover p { color: #E8EBF7 !important; }
button[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] { background: linear-gradient(90deg, #22D3EE, #A78BFA); box-shadow: 0 6px 24px rgba(34,211,238,.35); }
button[data-baseweb="tab"][aria-selected="true"] p, [role="tab"][aria-selected="true"] p { color: #070B1A !important; font-weight: 800; }

/* tombol */
.stButton button { background: rgba(255,255,255,.05) !important; color: #E8EBF7 !important; border: 1px solid rgba(255,255,255,.18) !important;
  border-radius: 999px !important; font-weight: 700 !important; transition: all .2s ease; }
.stButton button:hover { border-color: #22D3EE !important; box-shadow: 0 0 22px rgba(34,211,238,.35); transform: translateY(-2px); }

/* teks bagian */
.eyebrow { font-family: 'JetBrains Mono', monospace; font-size: .78rem; letter-spacing: 2.5px; color: #22D3EE; margin: 18px 0 6px; }
.sec { font-family: 'Sora', sans-serif; font-size: 2.1rem; font-weight: 800; color: #E8EBF7; letter-spacing: -1px; margin-bottom: 6px; }
.sub { color: #9AA3C7; font-size: 1.02rem; margin-bottom: 20px; }
.cards { display: grid; gap: 18px; }
.c4 { grid-template-columns: repeat(4, 1fr); }
.c3 { grid-template-columns: repeat(3, 1fr); }
.find { padding: 22px; transition: transform .25s ease, border-color .25s ease; }
.find:hover { transform: translateY(-6px); border-color: rgba(34,211,238,.5); }
.find .e { font-size: 1.9rem; }
.find .h { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.12rem; color: #E8EBF7; margin: 10px 0 6px; }
.find .d { color: #9AA3C7; font-size: .95rem; line-height: 1.55; }
.find .big { font-family: 'Sora', sans-serif; font-size: 2.2rem; font-weight: 800; }
.road { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; position: relative; margin: 8px 0 6px; }
.road::before { content: ""; position: absolute; left: 6%; right: 6%; top: 26px; height: 2px; background: linear-gradient(90deg, #22D3EE, #A78BFA, #F472B6); opacity: .6; }
.node { text-align: center; position: relative; }
.node .o { width: 54px; height: 54px; margin: 0 auto 10px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  font-family: 'JetBrains Mono', monospace; font-weight: 700; color: #070B1A; background: linear-gradient(135deg, #22D3EE, #A78BFA); box-shadow: 0 0 24px rgba(167,139,250,.45); }
.node .n { font-family: 'Sora', sans-serif; font-weight: 700; color: #E8EBF7; font-size: 1rem; }
.node .x { color: #9AA3C7; font-size: .85rem; line-height: 1.45; margin-top: 4px; }
.warn { display: flex; gap: 14px; align-items: center; padding: 16px 20px; margin-top: 22px; border-radius: 18px;
  background: linear-gradient(90deg, rgba(244,114,182,.12), rgba(167,139,250,.08)); border: 1px solid rgba(244,114,182,.3); color: #E8EBF7; font-size: .97rem; }

/* papan skor */
.score { padding: 22px; position: relative; overflow: hidden; }
.score.win { border-color: rgba(34,211,238,.6); box-shadow: 0 0 40px rgba(34,211,238,.18), 0 20px 60px rgba(0,0,0,.35); }
.score .nm { font-family: 'Sora', sans-serif; font-weight: 800; font-size: 1.35rem; color: #E8EBF7; }
.crown { position: absolute; right: 18px; top: 18px; font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: 1.5px; color: #070B1A;
  background: linear-gradient(90deg, #22D3EE, #A3E635); border-radius: 999px; padding: 4px 12px; font-weight: 700; }
.bar { margin-top: 14px; }
.bar .lb { display: flex; justify-content: space-between; font-size: .88rem; color: #9AA3C7; margin-bottom: 6px; }
.bar .lb b { font-family: 'JetBrains Mono', monospace; color: #E8EBF7; }
.track { height: 9px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }
.fill { height: 100%; border-radius: 999px; animation: grow 1.2s cubic-bezier(.2,.8,.2,1) both; transform-origin: left; }
@keyframes grow { from { transform: scaleX(0); } }

/* hasil prediksi */
.verdict { padding: 26px 28px; position: relative; overflow: hidden; }
.verdict .lab { font-family: 'JetBrains Mono', monospace; font-size: .78rem; letter-spacing: 2px; color: #9AA3C7; }
.verdict .res { font-family: 'Sora', sans-serif; font-size: 3rem; font-weight: 800; line-height: 1.05; margin: 8px 0 10px; }
.verdict .d { color: #C9CFE6; line-height: 1.6; font-size: 1rem; }
.pct { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 16px; }
.pct div { border-radius: 14px; padding: 10px 12px; background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08); font-size: .88rem; color: #C9CFE6; line-height: 1.45; }
.pct b { color: #E8EBF7; font-family: 'JetBrains Mono', monospace; }
.foot { text-align: center; color: #6F78A0; font-size: .88rem; margin-top: 46px; }
label, [data-testid="stWidgetLabel"] p { color: #C9CFE6 !important; font-weight: 600 !important; }
@media (max-width: 960px) { .hero, .c4, .c3, .road { grid-template-columns: 1fr; } .hero .t { font-size: 2.6rem; } .road::before { display: none; } }
</style>
<div class="aurora"><span class="a1"></span><span class="a2"></span><span class="a3"></span><div class="grid"></div></div>
"""

ECG_PATH = ("M0 95 H70 L82 95 L92 75 L104 95 L120 95 L134 20 L150 160 L164 95 L190 95 L206 70 L226 95 H300 "
            "L312 95 L322 75 L334 95 L350 95 L364 20 L380 160 L394 95 L420 95 L436 70 L456 95 H530 "
            "L542 95 L552 75 L564 95 L580 95 L594 20 L610 160 L624 95 L650 95 L666 70 L686 95 H760 "
            "L772 95 L782 75 L794 95 L810 95 L824 20 L840 160 L854 95 L880 95 L896 70 L916 95 H990 "
            "L1002 95 L1012 75 L1024 95 L1040 95 L1054 20 L1070 160 L1084 95 L1110 95 L1126 70 L1146 95 H1220")
HEART = ('<svg class="heart" viewBox="0 0 100 90"><defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">'
         '<stop offset="0" stop-color="#F472B6"/><stop offset="1" stop-color="#A78BFA"/></linearGradient></defs>'
         '<path d="M50 87 C20 65 2 48 2 27 C2 12 13 2 27 2 C37 2 45 8 50 15 C55 8 63 2 73 2 C87 2 98 12 98 27 '
         'C98 48 80 65 50 87 Z" fill="url(#hg)"/></svg>')


def html(s):
    """Tulis HTML tanpa indentasi supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def layar_ekg(warna, kecepatan):
    return (f'<div class="screen" style="--clr:{warna};--spd:{kecepatan}s">'
            f'<svg class="ecg" viewBox="0 0 1220 180" preserveAspectRatio="none"><path d="{ECG_PATH}"/></svg>{HEART}</div>')


def gaya(fig, tinggi=380, judul=None):
    fig.update_layout(
        title=dict(text=judul, font=dict(family="Sora, sans-serif", size=19, color=TXT), x=0.01) if judul else None,
        font=dict(family="Manrope, sans-serif", color="#C9CFE6", size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=tinggi, margin=dict(l=10, r=10, t=56 if judul else 16, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, title=None),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=CYAN, font=dict(color=TXT, family="Manrope")),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False, linecolor="rgba(255,255,255,.15)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False, linecolor="rgba(255,255,255,.15)")
    return fig


@st.cache_resource
def muat_model():
    return (joblib.load("model/model_terbaik.joblib"), joblib.load("model/kolom_fitur.joblib"),
            joblib.load("model/info_model.joblib"))


@st.cache_data
def muat_excel(path, **kwargs):
    return pd.read_excel(path, **kwargs) if os.path.exists(path) else None


model, fitur, info = muat_model()
df = muat_excel("output/dataset_bersih.xlsx")
nested = muat_excel("output/hasil_nested_cv.xlsx", index_col=0)
uji = muat_excel("output/hasil_evaluasi_data_uji.xlsx", index_col=0)
ranking = muat_excel("output/ranking_fitur.xlsx", index_col=0)

html(CSS)

# ------------------------------------------------------------------------- hero
n_pasien = len(df) if df is not None else 296
auc_uji = info["metrik_uji"].get("ROC-AUC", 0)
html(f"""
<div class="hero">
<div>
<span class="badge"><i></i>FINAL PROJECT · DATA MINING &amp; VISUALISASI</span>
<div class="t">Baca risiko jantung <span class="grad">sebelum terlambat.</span></div>
<div class="s">CardioScope memakai Random Forest yang sudah diadu dengan Decision Tree dan KNN untuk memperkirakan risiko serangan jantung dari tujuh data klinis. Geser nilainya, lihat hasilnya berubah seketika.</div>
<div class="team"><span>Kelompok 3</span><span>Nur Habibah Putri Nastiti</span><span>Amanda Salsabiila Supriyatmo</span><span>Nanda Wardhana</span></div>
</div>
<div class="glass monitor">
<div class="mon-top"><span>CARDIOSCOPE · MONITOR</span><span><b>●</b> ONLINE</span></div>
{layar_ekg(CYAN, 3.2)}
<div class="vitals">
<div class="vital"><div class="k">PASIEN</div><div class="v"><span class="count" style="--to:{n_pasien}"></span></div></div>
<div class="vital"><div class="k">FITUR</div><div class="v"><span class="count" style="--to:{len(fitur)}"></span></div></div>
<div class="vital"><div class="k">ROC-AUC UJI</div><div class="v">{auc_uji:.3f}</div></div>
</div>
</div>
</div>
""")

tab1, tab_story, tab2, tab3, tab4, tab_why = st.tabs(["✦ Ringkasan", "📖 Cerita Data", "◎ Eksplorasi", "◆ Model", "♥ Simulasi Live", "🧠 Kenapa?"])

# --------------------------------------------------------------------- Ringkasan
with tab1:
    html('<div class="eyebrow">// PERJALANAN DATA</div><div class="sec">Dari data mentah ke prediksi</div>'
         '<div class="sub">Enam tahap analisis, dengan data uji yang disisihkan sejak awal supaya evaluasinya jujur.</div>')
    html("""
<div class="glass" style="padding:26px 18px 22px"><div class="road">
<div class="node"><div class="o">01</div><div class="n">Preprocessing</div><div class="x">303 → 296 pasien</div></div>
<div class="node"><div class="o">02</div><div class="n">Eksplorasi</div><div class="x">Grafik dan uji statistik</div></div>
<div class="node"><div class="o">03</div><div class="n">Seleksi fitur</div><div class="x">13 → 7 fitur</div></div>
<div class="node"><div class="o">04</div><div class="n">Pemodelan</div><div class="x">3 model, nested CV</div></div>
<div class="node"><div class="o">05</div><div class="n">Evaluasi</div><div class="x">60 pasien data uji</div></div>
<div class="node"><div class="o">06</div><div class="n">Deployment</div><div class="x">Aplikasi ini</div></div>
</div></div>
""")
    html('<div class="eyebrow" style="margin-top:30px">// TEMUAN KUNCI</div><div class="sec">Empat hal yang kami pelajari</div>')
    html("""
<div class="cards c4">
<div class="glass find"><div class="e">⚖️</div><div class="h">Kelas seimbang</div><div class="d"><span class="big grad">54 : 46</span><br>risiko tinggi berbanding rendah, tanpa perlu oversampling.</div></div>
<div class="glass find"><div class="e">🔑</div><div class="h">Tiga variabel kunci</div><div class="d"><span class="big grad">caa · thall · cp</span><br>konsisten teratas di uji statistik, seleksi fitur, dan pohon keputusan.</div></div>
<div class="glass find"><div class="e">🏆</div><div class="h">Juara tipis</div><div class="d"><span class="big grad">0,001</span><br>selisih F1 Random Forest dan KNN di nested CV. ROC-AUC jadi penentu.</div></div>
<div class="glass find"><div class="e">🌀</div><div class="h">Plot twist</div><div class="d"><span class="big grad">158 bpm</span><br>rata-rata detak jantung maks. pasien risiko tinggi, lebih tinggi dari risiko rendah.</div></div>
</div>
""")
    html('<div class="warn">🩺 <div><b>Catatan:</b> CardioScope adalah alat bantu skrining berbasis pola statistik, bukan pengganti diagnosis tenaga medis.</div></div>')

# ------------------------------------------------------------------ Cerita Data
from scipy.stats import chi2_contingency  # noqa: E402

STORY_CSS = """
<style>
.chap { display: flex; align-items: center; gap: 14px; margin-bottom: 6px; }
.chap .no { font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: .8rem; letter-spacing: 2px; color: #070B1A;
  background: linear-gradient(90deg, #22D3EE, #A78BFA); border-radius: 999px; padding: 4px 12px; }
.chap .q { font-family: 'Sora', sans-serif; font-size: 1.45rem; font-weight: 700; color: #E8EBF7; }
.ans { display: flex; gap: 12px; align-items: flex-start; border-radius: 16px; padding: 14px 18px; margin: 10px 0 4px; font-size: 1rem; line-height: 1.55; color: #E8EBF7; animation: pop .45s cubic-bezier(.2,.8,.2,1) both; }
.ans.ok { background: rgba(163,230,53,.12); border: 1px solid rgba(163,230,53,.45); }
.ans.no { background: rgba(244,114,182,.12); border: 1px solid rgba(244,114,182,.45); }
.ans .ic { font-size: 1.5rem; line-height: 1; }
@keyframes pop { from { opacity: 0; transform: translateY(10px) scale(.98); } }
.prog { display: flex; gap: 8px; margin: 4px 0 22px; }
.prog span { flex: 1; height: 8px; border-radius: 999px; background: rgba(255,255,255,.08); }
.prog span.on { background: linear-gradient(90deg, #22D3EE, #A78BFA); box-shadow: 0 0 14px rgba(34,211,238,.5); }
.prog span.ok { background: linear-gradient(90deg, #A3E635, #22D3EE); box-shadow: 0 0 14px rgba(163,230,53,.5); }
.final { text-align: center; padding: 34px 20px; }
.final .big { font-family: 'Sora', sans-serif; font-size: 4rem; font-weight: 800; line-height: 1; }
.final .d { color: #C9CFE6; margin-top: 10px; font-size: 1.05rem; }
.why-h { font-family: 'Sora', sans-serif; font-size: 1.3rem; font-weight: 700; color: #E8EBF7; margin-bottom: 4px; }
.why-s { color: #9AA3C7; font-size: .95rem; margin-bottom: 12px; line-height: 1.55; }
.votes { display: grid; grid-template-columns: repeat(20, 1fr); gap: 6px; margin: 12px 0 8px; }
.votes i { aspect-ratio: 1; border-radius: 50%; animation: dot .5s ease both; }
@keyframes dot { from { opacity: 0; transform: scale(.2); } }
.vlegend { display: flex; gap: 18px; color: #C9CFE6; font-size: .92rem; flex-wrap: wrap; }
.vlegend b { font-family: 'JetBrains Mono', monospace; }
.path { display: flex; flex-direction: column; gap: 10px; margin-top: 8px; }
.stepr { display: flex; align-items: center; gap: 12px; border-radius: 14px; padding: 12px 16px; background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.1); animation: pop .4s ease both; }
.stepr .k { font-family: 'JetBrains Mono', monospace; font-size: .75rem; color: #070B1A; background: #22D3EE; border-radius: 999px; padding: 3px 10px; font-weight: 700; }
.stepr .t { color: #E8EBF7; font-size: .98rem; }
.stepr .t b { font-family: 'JetBrains Mono', monospace; }
.leaf { border-radius: 16px; padding: 14px 18px; font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.1rem; color: #070B1A; animation: pop .4s ease both; }
</style>
"""


def cramers_v(data, col):
    tab = pd.crosstab(data[col], data["output"])
    chi2 = chi2_contingency(tab)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


def buka(no):
    st.session_state[f"open_{no}"] = True


def ulangi_cerita():
    for k in list(st.session_state.keys()):
        if k.startswith("tebak_") or k.startswith("open_"):
            del st.session_state[k]


def bab(no, pertanyaan, opsi, benar, tampil, insight):
    with st.container(key=f"kartu_bab{no}"):
        html(f'<div class="chap"><span class="no">BAB {no}</span><span class="q">{pertanyaan}</span></div>')
        terbuka = st.session_state.get(f"open_{no}", False)
        pilih = st.radio("Tebakanmu", opsi, index=None, key=f"tebak_{no}", horizontal=True,
                         disabled=terbuka, label_visibility="collapsed")
        if not terbuka:
            st.button("🔓 Buka jawaban", key=f"btn_{no}", on_click=buka, args=(no,), disabled=pilih is None)
            return
        ok = pilih == benar
        html(f'<div class="ans {"ok" if ok else "no"}"><span class="ic">{"🎯" if ok else "🤯"}</span>'
             f'<div><b>{"Tepat!" if ok else "Meleset!"}</b> Jawabannya <b>{benar}</b>. {insight}</div></div>')
        tampil()


with tab_story:
    html(STORY_CSS)
    html('<div class="eyebrow">// MODE CERITA</div><div class="sec">Tebak dulu, baru lihat datanya</div>'
         '<div class="sub">Lima pertanyaan dari data 296 pasien. Pilih tebakanmu, buka jawabannya, dan lihat seberapa jago intuisimu.</div>')
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Risiko rendah", 1: "Risiko tinggi"})
        KUNCI = {}
        total_bab = 5
        status = []
        for i in range(1, total_bab + 1):
            if st.session_state.get(f"open_{i}"):
                status.append("ok" if st.session_state.get(f"tebak_{i}") == st.session_state.get(f"kunci_{i}") else "on")
            else:
                status.append("")
        html('<div class="prog">' + "".join(f'<span class="{s}"></span>' for s in status) + '</div>')

        # Bab 1: komposisi kelas
        pct = d["output"].mean()
        opsi1 = {"Sekitar 25%": .25, "Sekitar 54%": .54, "Sekitar 80%": .80}
        b1 = min(opsi1, key=lambda k: abs(opsi1[k] - pct))
        st.session_state["kunci_1"] = b1

        def tampil1():
            hit = d["kelas"].value_counts().reindex(["Risiko tinggi", "Risiko rendah"])
            fig = go.Figure(go.Pie(labels=hit.index, values=hit.values, hole=.68, sort=False,
                                   marker=dict(colors=[PINK, CYAN], line=dict(color=BG, width=4)),
                                   textinfo="percent", insidetextorientation="horizontal",
                                   textfont=dict(size=15, color=BG, family="Sora")))
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(1, f"Dari {len(d)} pasien, berapa persen yang berisiko tinggi?", list(opsi1), b1, tampil1,
            f"Tepatnya {pct:.1%}. Kelasnya cukup seimbang, jadi model tidak perlu teknik penyeimbangan data seperti oversampling.")

        # Bab 2: usia
        m_hi, m_lo = d.loc[d.output == 1, "age"].mean(), d.loc[d.output == 0, "age"].mean()
        b2 = "Lebih muda" if m_hi < m_lo else "Lebih tua"
        st.session_state["kunci_2"] = b2

        def tampil2():
            fig = go.Figure()
            for kelas in ["Risiko tinggi", "Risiko rendah"]:
                fig.add_trace(go.Violin(y=d.loc[d.kelas == kelas, "age"], name=kelas, box_visible=True, meanline_visible=True,
                                        line_color=WARNA_KELAS[kelas], fillcolor=WARNA_KELAS[kelas], opacity=.55))
            fig.update_layout(showlegend=False, yaxis_title="Usia (tahun)")
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(2, "Dibanding pasien risiko rendah, pasien risiko tinggi cenderung…", ["Lebih tua", "Lebih muda", "Sama saja"], b2, tampil2,
            f"Rata-rata usia pasien risiko tinggi {m_hi:.1f} tahun, sedangkan risiko rendah {m_lo:.1f} tahun. Berlawanan dengan intuisi, jadi kami membacanya sebagai pola data, bukan sebab-akibat.")

        # Bab 3: detak jantung maksimum
        t_hi, t_lo = d.loc[d.output == 1, "thalachh"].mean(), d.loc[d.output == 0, "thalachh"].mean()
        b3 = "Lebih tinggi" if t_hi > t_lo else "Lebih rendah"
        st.session_state["kunci_3"] = b3

        def tampil3():
            fig = go.Figure()
            for kelas in ["Risiko tinggi", "Risiko rendah"]:
                fig.add_trace(go.Histogram(x=d.loc[d.kelas == kelas, "thalachh"], name=kelas, opacity=.7,
                                           marker=dict(color=WARNA_KELAS[kelas]), nbinsx=22))
            fig.update_layout(barmode="overlay", xaxis_title="Detak jantung maksimum (bpm)", yaxis_title="Jumlah pasien")
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(3, "Detak jantung maksimum pasien risiko tinggi itu…", ["Lebih tinggi", "Lebih rendah"], b3, tampil3,
            f"Rata-ratanya {t_hi:.1f} bpm untuk risiko tinggi dan {t_lo:.1f} bpm untuk risiko rendah. Selisih sekitar {abs(t_hi - t_lo):.0f} denyut ini membuat thalachh jadi salah satu fitur model.")

        # Bab 4: variabel terkuat
        kandidat = [c for c in ["thall", "cp", "fbs", "sex"] if c in d.columns]
        nilai_v = {c: cramers_v(d, c) for c in kandidat}
        b4 = max(nilai_v, key=nilai_v.get)
        st.session_state["kunci_4"] = b4

        def tampil4():
            s = pd.Series(nilai_v).sort_values()
            fig = go.Figure(go.Bar(x=s.values, y=[f"{NAMA[c]} ({c})" for c in s.index], orientation="h",
                                   marker=dict(color=[CYAN if c == b4 else "rgba(255,255,255,.18)" for c in s.index], cornerradius=8),
                                   text=[f"{v:.3f}" for v in s.values], textposition="outside", cliponaxis=False))
            fig.update_xaxes(range=[0, .65], title="Cramer's V (kekuatan hubungan dengan target)")
            st.plotly_chart(gaya(fig, 300), width="stretch")
        bab(4, "Dari empat variabel ini, mana yang paling kuat berhubungan dengan risiko?", kandidat, b4, tampil4,
            f"{NAMA[b4]} ({b4}) punya Cramer's V {nilai_v[b4]:.3f}. Sebaliknya, gula darah puasa (fbs) praktis tidak berhubungan sama sekali.")

        # Bab 5: model juara
        if nested is not None and "f1" in nested.columns:
            b5 = nested["f1"].idxmax()
            st.session_state["kunci_5"] = b5

            def tampil5():
                met = [m for m in ["f1", "roc_auc", "recall"] if m in nested.columns]
                lbl = {"f1": "F1", "roc_auc": "ROC-AUC", "recall": "Recall"}
                fig = go.Figure()
                for nama in nested.index:
                    fig.add_trace(go.Bar(name=nama, x=[lbl[m] for m in met], y=[nested.loc[nama, m] for m in met],
                                         marker=dict(color=WARNA_MODEL.get(nama, TXT), cornerradius=8),
                                         text=[f"{nested.loc[nama, m]:.3f}" for m in met], textposition="outside", cliponaxis=False))
                fig.update_yaxes(range=[.7, 1])
                fig.update_layout(barmode="group")
                st.plotly_chart(gaya(fig, 340), width="stretch")
            selisih = abs(nested["f1"].nlargest(2).diff().iloc[-1])
            bab(5, "Di nested cross validation, model mana yang juara?", list(nested.index), b5, tampil5,
                f"Selisih F1 dengan peringkat kedua hanya {selisih:.3f}, jadi persaingannya sangat ketat. ROC-AUC yang lebih tinggi membuat {b5} dipilih untuk aplikasi.")

        dibuka = sum(1 for i in range(1, total_bab + 1) if st.session_state.get(f"open_{i}"))
        benar_n = sum(1 for i in range(1, total_bab + 1) if st.session_state.get(f"open_{i}")
                      and st.session_state.get(f"tebak_{i}") == st.session_state.get(f"kunci_{i}"))
        if dibuka == total_bab:
            pesan = ("Intuisimu setajam model!" if benar_n >= 4 else
                     "Lumayan! Data memang suka bikin kejutan." if benar_n >= 2 else
                     "Data penuh plot twist, kan? Itulah gunanya analisis.")
            html(f'<div class="glass final"><div class="big grad">{benar_n}/{total_bab}</div><div class="d">{pesan}</div></div>')
        st.button("↺ Ulangi cerita", on_click=ulangi_cerita)


# -------------------------------------------------------------------- Eksplorasi
with tab2:
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Risiko rendah", 1: "Risiko tinggi"})
        html('<div class="eyebrow">// EKSPLORASI INTERAKTIF</div><div class="sec">Bongkar isi datanya</div>'
             '<div class="sub">Pilih variabel sesukamu. Arahkan kursor ke grafik untuk detailnya.</div>')

        k1, k2 = st.columns([1, 1.7], gap="large")
        with k1:
            with st.container(key="kartu_donut"):
                hit = d["kelas"].value_counts().reindex(["Risiko tinggi", "Risiko rendah"])
                fig = go.Figure(go.Pie(labels=hit.index, values=hit.values, hole=.7, sort=False,
                                       marker=dict(colors=[PINK, CYAN], line=dict(color=BG, width=4)),
                                       textinfo="percent", textfont=dict(size=15, color=BG, family="Sora")))
                fig.add_annotation(text=f"<b style='font-size:30px'>{len(d)}</b><br>pasien", showarrow=False,
                                   font=dict(family="Sora", size=15, color=TXT))
                st.plotly_chart(gaya(fig, 420, "Komposisi kelas"), width="stretch")
        with k2:
            with st.container(key="kartu_violin"):
                v = st.selectbox("Variabel numerik", NUM_ALL, index=3, format_func=lambda c: f"{NAMA[c]} ({c})")
                fig = go.Figure()
                for kelas in ["Risiko tinggi", "Risiko rendah"]:
                    s = d.loc[d["kelas"] == kelas, v]
                    fig.add_trace(go.Violin(y=s, name=kelas, box_visible=True, meanline_visible=True,
                                            line_color=WARNA_KELAS[kelas], fillcolor=WARNA_KELAS[kelas],
                                            opacity=.55, points="outliers", marker=dict(size=5)))
                fig.update_layout(showlegend=False, yaxis_title=f"{NAMA[v]} {SATUAN.get(v, '')}".strip(), violingap=.35)
                st.plotly_chart(gaya(fig, 340, f"Sebaran {NAMA[v].lower()} per kelas"), width="stretch")

        k3, k4 = st.columns([1.2, 1], gap="large")
        with k3:
            with st.container(key="kartu_korelasi"):
                kor = d[NUM_ALL + CAT_ALL + ["output"]].corr()["output"].drop("output").sort_values()
                fig = go.Figure(go.Bar(x=kor.values, y=[f"{NAMA[i]} ({i})" for i in kor.index], orientation="h",
                                       marker=dict(color=[PINK if x > 0 else CYAN for x in kor.values], cornerradius=8),
                                       text=[f"{x:+.2f}" for x in kor.values], textposition="outside", cliponaxis=False))
                fig.update_xaxes(range=[-0.65, 0.65], title="Korelasi dengan target (merah muda = searah, biru = berlawanan)")
                st.plotly_chart(gaya(fig, 470, "Siapa paling dekat dengan target?"), width="stretch")
        with k4:
            with st.container(key="kartu_kategori"):
                c = st.selectbox("Variabel kategorik", CAT_ALL, index=6, format_func=lambda x: f"{NAMA[x]} ({x})")
                p = d.groupby(c)["output"].agg(["mean", "count"]).reset_index()
                fig = go.Figure(go.Bar(x=p[c].astype(str), y=p["mean"],
                                       marker=dict(color=p["mean"], colorscale=[[0, CYAN], [1, PINK]], cmin=0, cmax=1, cornerradius=10),
                                       text=[f"{m:.0%}" for m in p["mean"]], textposition="outside", cliponaxis=False,
                                       customdata=p["count"], hovertemplate="Kategori %{x}<br>Risiko tinggi %{y:.0%}<br>n = %{customdata}<extra></extra>"))
                fig.update_xaxes(type="category", title=f"Kategori {c}")
                fig.update_yaxes(tickformat=".0%", range=[0, 1.15], title="Proporsi risiko tinggi")
                st.plotly_chart(gaya(fig, 380, "Peluang risiko tinggi per kategori"), width="stretch")

        with st.expander("🔍 Lihat heatmap korelasi lengkap dan dataset bersih"):
            kor_all = d[NUM_ALL + CAT_ALL + ["output"]].corr()
            fig = go.Figure(go.Heatmap(z=kor_all.values, x=kor_all.columns, y=kor_all.index, zmin=-1, zmax=1,
                                       colorscale=[[0, CYAN], [.5, PANEL], [1, PINK]], xgap=2, ygap=2,
                                       text=kor_all.round(2).values, texttemplate="%{text}", textfont=dict(size=10)))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(gaya(fig, 520), width="stretch")
            st.dataframe(df, width="stretch", hide_index=True)

# ------------------------------------------------------------------------- Model
with tab3:
    html('<div class="eyebrow">// ADU MODEL</div><div class="sec">Siapa juaranya?</div>'
         '<div class="sub">Pemenang ditentukan dari nested cross validation di data latih, karena lebih stabil daripada satu kali uji pada 60 pasien.</div>')
    if nested is not None:
        juara = nested["f1"].idxmax()
        kartu = ""
        for nama in ["Decision Tree", "Random Forest", "KNN"]:
            if nama not in nested.index:
                continue
            r = nested.loc[nama]
            w = WARNA_MODEL[nama]
            bars = "".join(
                f'<div class="bar"><div class="lb"><span>{lbl}</span><b>{r[k]:.3f}</b></div>'
                f'<div class="track"><div class="fill" style="width:{r[k]*100:.1f}%;background:linear-gradient(90deg,{w},{w}88);animation-delay:{i*.12:.2f}s"></div></div></div>'
                for i, (lbl, k) in enumerate([("F1", "f1"), ("ROC-AUC", "roc_auc"), ("Recall", "recall"), ("Accuracy", "accuracy")]) if k in r)
            menang = nama == juara
            kartu += (f'<div class="glass score{" win" if menang else ""}">{"<span class=crown>JUARA</span>" if menang else ""}'
                      f'<div class="nm" style="color:{w}">{nama}</div>{bars}</div>')
        html(f'<div class="cards c3">{kartu}</div>')
        st.write("")

        k1, k2 = st.columns(2, gap="large")
        with k1:
            with st.container(key="kartu_radar"):
                met = [m for m in ["accuracy", "precision", "recall", "f1", "roc_auc"] if m in nested.columns]
                lbl = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
                fig = go.Figure()
                for nama in nested.index:
                    vals = [nested.loc[nama, m] for m in met]
                    fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[lbl[m] for m in met] + [lbl[met[0]]],
                                                  name=nama, fill="toself", line=dict(color=WARNA_MODEL.get(nama, TXT), width=3),
                                                  opacity=.75))
                fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                             radialaxis=dict(range=[.75, .95], gridcolor="rgba(255,255,255,.1)", tickfont=dict(size=10), angle=90),
                                             angularaxis=dict(gridcolor="rgba(255,255,255,.1)", tickfont=dict(size=13, color=TXT))))
                st.plotly_chart(gaya(fig, 440, "Radar nested CV"), width="stretch")
        with k2:
            with st.container(key="kartu_dumbbell"):
                if uji is not None and "F1" in uji.columns:
                    fig = go.Figure()
                    for nama in ["Decision Tree", "Random Forest", "KNN"]:
                        if nama in nested.index and nama in uji.index:
                            a, b = nested.loc[nama, "f1"], uji.loc[nama, "F1"]
                            fig.add_trace(go.Scatter(x=[b, a], y=[nama, nama], mode="lines", showlegend=False,
                                                     line=dict(color="rgba(255,255,255,.25)", width=6)))
                    for lab, src, col, sym in [("Nested CV (236 pasien)", nested["f1"], CYAN, "circle"),
                                               ("Data uji (60 pasien)", uji["F1"], PINK, "diamond")]:
                        fig.add_trace(go.Scatter(x=src.values, y=src.index, mode="markers+text", name=lab,
                                                 marker=dict(size=20, color=col, symbol=sym, line=dict(color=BG, width=2)),
                                                 text=[f"{x:.3f}" for x in src.values], textposition="top center",
                                                 textfont=dict(color=col, family="JetBrains Mono")))
                    fig.update_xaxes(range=[.72, .9], title="F1-score")
                    st.plotly_chart(gaya(fig, 440, "F1: nested CV vs data uji"), width="stretch")
                    st.caption("Skor turun di data uji, tapi selisih antarmodel di sana cuma 1 sampai 2 pasien. Satu pasien ≈ 1,7% accuracy.")

    if ranking is not None and "rata_rata" in ranking.columns:
        with st.container(key="kartu_ranking"):
            r = ranking.reset_index().rename(columns={ranking.index.name or "index": "fitur"}).sort_values("rata_rata", ascending=False)
            fig = go.Figure(go.Bar(x=r["rata_rata"], y=[f"{NAMA.get(f, f)} ({f})" for f in r["fitur"]], orientation="h",
                                   marker=dict(color=[CYAN if f in fitur else "rgba(255,255,255,.14)" for f in r["fitur"]], cornerradius=8),
                                   text=["dipakai" if f in fitur else "" for f in r["fitur"]], textposition="inside",
                                   insidetextfont=dict(color=BG, family="JetBrains Mono")))
            fig.update_xaxes(title="Rata-rata ranking: semakin pendek semakin penting")
            st.plotly_chart(gaya(fig, 470, "Seleksi fitur: 7 masuk tim"), width="stretch")

# --------------------------------------------------------------- Simulasi Live
with tab4:
    html('<div class="eyebrow">// SIMULASI LIVE</div><div class="sec">Geser, lihat, pahami</div>'
         '<div class="sub">Tidak perlu tekan tombol. Setiap perubahan langsung dihitung ulang oleh model.</div>')

    def info_kol(col, lo, hi, med):
        if df is not None and col in df:
            return float(df[col].min()), float(df[col].max()), float(df[col].median())
        return lo, hi, med

    def opsi(col):
        return sorted(int(v) for v in df[col].unique()) if df is not None else [0, 1, 2, 3]

    BAWAAN = {}
    for f in fitur:
        if f in CAT_ALL:
            BAWAAN[f] = int(df[f].mode()[0]) if df is not None else 0
        else:
            lo, hi, med = info_kol(f, 0, 600, 100)
            BAWAAN[f] = round(med, 1) if f == "oldpeak" else int(med)
    PROFIL = {
        "🧑 Pasien A": {"caa": 0, "thall": 2, "thalachh": 172, "oldpeak": 0.0, "cp": 2, "exng": 0, "chol": 230},
        "🧓 Pasien B": {"caa": 2, "thall": 3, "thalachh": 125, "oldpeak": 2.6, "cp": 0, "exng": 1, "chol": 285},
        "↺ Median data": BAWAAN,
    }
    for f, v in BAWAAN.items():
        st.session_state.setdefault(f"sim_{f}", v)

    def set_profil(nama):
        for k, v in PROFIL[nama].items():
            if k in fitur:
                st.session_state[f"sim_{k}"] = v

    pc = st.columns(len(PROFIL) + 2)
    for i, nama in enumerate(PROFIL):
        pc[i].button(nama, on_click=set_profil, args=(nama,), width="stretch")

    kiri, kanan = st.columns([1, 1.15], gap="large")
    masukan = {}
    with kiri:
        with st.container(key="kartu_input"):
            for f in fitur:
                label = f"{NAMA.get(f, f)} ({f})"
                key = f"sim_{f}"
                if f in ("exng", "fbs", "sex"):
                    teks = {"exng": ("Tidak", "Ya"), "fbs": ("Tidak", "Ya"), "sex": ("Perempuan", "Laki-laki")}[f]
                    if hasattr(st, "segmented_control"):
                        val = st.segmented_control(label, [0, 1], key=key, format_func=lambda v, t=teks: t[v], help=BANTUAN.get(f))
                    else:
                        val = st.radio(label, [0, 1], key=key, horizontal=True, format_func=lambda v, t=teks: t[v], help=BANTUAN.get(f))
                elif f in CAT_ALL:
                    if hasattr(st, "segmented_control"):
                        val = st.segmented_control(label, opsi(f), key=key, help=BANTUAN.get(f))
                    else:
                        val = st.radio(label, opsi(f), key=key, horizontal=True, help=BANTUAN.get(f))
                elif f == "oldpeak":
                    lo, hi, _ = info_kol(f, 0.0, 6.2, 0.8)
                    val = st.slider(label, float(lo), float(hi), step=0.1, key=key, help=BANTUAN.get(f))
                else:
                    lo, hi, _ = info_kol(f, 0, 600, 100)
                    val = st.slider(label, int(lo), int(hi), step=1, key=key,
                                    help=f"{BANTUAN.get(f, '')} Satuan: {SATUAN.get(f, '-')}.")
                masukan[f] = BAWAAN[f] if val is None else val

    X_baru = pd.DataFrame([masukan])[fitur]
    peluang = float(model.predict_proba(X_baru)[0, 1])
    tinggi = int(model.predict(X_baru)[0]) == 1
    warna = PINK if tinggi else LIME
    kecepatan = round(2.6 - 1.7 * peluang, 2)

    with kanan:
        persen = []
        if df is not None:
            for f in [x for x in fitur if x in NUM_ALL]:
                q = (df[f] < masukan[f]).mean()
                persen.append(f"<div>{NAMA[f]} <b>{masukan[f]:g}</b> berada di atas <b>{q:.0%}</b> pasien di data</div>")
        pesan = ("Pola klinis ini mirip dengan pasien berisiko tinggi di dataset. Sebaiknya dikonsultasikan ke tenaga medis."
                 if tinggi else "Pola klinis ini lebih mirip dengan pasien berisiko rendah di dataset. Tetap jaga pola hidup sehat.")
        html(f"""
<div class="glass verdict" style="border-color:{warna}66;box-shadow:0 0 50px {warna}22, 0 20px 60px rgba(0,0,0,.35)">
<div class="mon-top"><span>HASIL · {info['nama_model'].upper()}</span><span><b style="color:{warna}">●</b> LIVE</span></div>
{layar_ekg(warna, kecepatan)}
<div class="lab">PROBABILITAS RISIKO TINGGI</div>
<div class="res" style="color:{warna}">{peluang:.0%} · {"Risiko tinggi" if tinggi else "Risiko rendah"}</div>
<div class="d">{pesan}</div>
<div class="pct">{''.join(persen)}</div><div class="d" style="margin-top:14px;font-size:.92rem;color:#9AA3C7">🧠 Penasaran alasannya? Buka tab <b>Kenapa?</b></div>
</div>
""")
        with st.container(key="kartu_whatif"):
            num_fitur = [x for x in fitur if x in NUM_ALL]
            if num_fitur:
                pilih = st.selectbox("🔮 Bagaimana kalau nilai ini diubah?", num_fitur, format_func=lambda c: f"{NAMA[c]} ({c})")
                lo, hi, _ = info_kol(pilih, 0, 600, 100)
                grid = np.linspace(lo, hi, 60)
                X_grid = pd.concat([X_baru] * len(grid), ignore_index=True)
                X_grid[pilih] = grid
                kurva = model.predict_proba(X_grid[fitur])[:, 1]
                fig = go.Figure()
                fig.add_hrect(y0=.5, y1=1, fillcolor=PINK, opacity=.07, line_width=0)
                fig.add_trace(go.Scatter(x=grid, y=kurva, mode="lines", line=dict(color=CYAN, width=4, shape="spline"),
                                         fill="tozeroy", fillcolor="rgba(34,211,238,.12)", name="Probabilitas",
                                         hovertemplate=f"{NAMA[pilih]} %{{x:.1f}}<br>Risiko %{{y:.0%}}<extra></extra>"))
                fig.add_trace(go.Scatter(x=[masukan[pilih]], y=[peluang], mode="markers", name="Pasien ini",
                                         marker=dict(size=18, color=warna, line=dict(color=BG, width=3))))
                fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Probabilitas risiko tinggi")
                fig.update_xaxes(title=f"{NAMA[pilih]} {SATUAN.get(pilih, '')}".strip())
                fig.update_layout(showlegend=False)
                st.plotly_chart(gaya(fig, 320), width="stretch")
                st.caption("Nilai lain dibuat tetap, hanya variabel terpilih yang digeser. Area merah muda = zona risiko tinggi.")
    st.caption("Hasil ini simulasi berbasis model statistik dan bukan diagnosis medis.")

# ---------------------------------------------------------------------- Kenapa?
with tab_why:
    html(STORY_CSS)
    html('<div class="eyebrow">// BEDAH KEPUTUSAN MODEL</div><div class="sec">Kenapa hasilnya begitu?</div>'
         '<div class="sub">Semua analisis di sini memakai data pasien yang sedang kamu atur di tab Simulasi Live. Ubah nilainya di sana, lalu kembali ke sini.</div>')

    ringkas = " · ".join(f"{k} = {v:g}" for k, v in masukan.items())
    html(f'<div class="glass" style="padding:16px 20px;margin-bottom:22px;font-family:JetBrains Mono,monospace;font-size:.9rem;color:#C9CFE6">'
         f'PASIEN SAAT INI → {ringkas} &nbsp;|&nbsp; <span style="color:{warna}">risiko tinggi {peluang:.0%}</span></div>')

    k1, k2 = st.columns([1.1, 1], gap="large")
    with k1:
        with st.container(key="kartu_kontrib"):
            html('<div class="why-h">Fitur mana yang paling berpengaruh?</div>'
                 '<div class="why-s">Setiap fitur pasien ini diganti bergantian dengan nilai seluruh pasien di data, lalu dilihat seberapa besar probabilitasnya berubah. '
                 'Batang merah muda mendorong risiko naik, batang biru menurunkannya.</div>')
            if df is not None:
                basis = df[fitur].reset_index(drop=True)
                kontrib = {}
                for f in fitur:
                    Xr = pd.concat([X_baru] * len(basis), ignore_index=True)
                    Xr[f] = basis[f].values
                    kontrib[f] = peluang - float(model.predict_proba(Xr[fitur])[:, 1].mean())
                s = pd.Series(kontrib).sort_values()
                fig = go.Figure(go.Bar(
                    x=s.values * 100, y=[f"{NAMA.get(f, f)} = {masukan[f]:g}" for f in s.index], orientation="h",
                    marker=dict(color=[PINK if v > 0 else CYAN for v in s.values], cornerradius=8),
                    text=[f"{v * 100:+.1f} poin" for v in s.values], textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}<br>pengaruh %{x:+.1f} poin persen<extra></extra>"))
                lim = max(5, float(np.abs(s.values).max() * 100) * 1.5)
                fig.update_yaxes(ticksuffix="   ")
                fig.update_xaxes(range=[-lim, lim], title="Perubahan probabilitas risiko tinggi (poin persen)", zeroline=True,
                                 zerolinecolor="rgba(255,255,255,.35)")
                st.plotly_chart(gaya(fig, 400), width="stretch")
                top = s.abs().idxmax()
                arah = "menaikkan" if s[top] > 0 else "menurunkan"
                st.caption(f"Pengaruh terbesar untuk pasien ini datang dari {NAMA.get(top, top)} ({top} = {masukan[top]:g}), "
                           f"yang {arah} risiko sekitar {abs(s[top]) * 100:.1f} poin persen.")

    with k2:
        with st.container(key="kartu_vote"):
            html('<div class="why-h">Voting di dalam hutan</div>'
                 '<div class="why-s">Random Forest berisi banyak pohon keputusan. Setiap titik di bawah adalah satu pohon, '
                 'warnanya menunjukkan ke mana pohon itu condong untuk pasien ini.</div>')
            if hasattr(model, "estimators_"):
                arr = X_baru[fitur].values
                cond = [float(t.predict_proba(arr)[0, -1]) for t in model.estimators_]
                n_hi = sum(1 for c in cond if c > .5)
                titik = "".join(
                    f'<i style="background:{PINK if c > .5 else CYAN};opacity:{.45 + .55 * abs(c - .5) * 2:.2f};animation-delay:{(j % 40) * 12}ms"></i>'
                    for j, c in enumerate(cond))
                html(f'<div class="votes">{titik}</div>'
                     f'<div class="vlegend"><span><span style="color:{PINK}">●</span> condong risiko tinggi: <b>{n_hi}</b></span>'
                     f'<span><span style="color:{CYAN}">●</span> condong risiko rendah: <b>{len(cond) - n_hi}</b></span>'
                     f'<span>dari <b>{len(cond)}</b> pohon</span></div>')
                st.caption("Probabilitas akhir adalah rata-rata keyakinan semua pohon. Titik yang lebih pudar berarti pohonnya ragu-ragu.")
            else:
                st.info("Model akhir bukan Random Forest, jadi visual voting tidak tersedia.")

    if hasattr(model, "estimators_"):
        with st.container(key="kartu_path"):
            html('<div class="why-h">Ikuti jalan pasien di satu pohon</div>'
                 '<div class="why-s">Pilih nomor pohon untuk melihat pertanyaan apa saja yang dilewati pasien ini sampai tiba di keputusan akhirnya.</div>')
            no = st.slider("Nomor pohon", 1, len(model.estimators_), 1, key="no_pohon")
            pohon = model.estimators_[no - 1].tree_
            x = X_baru[fitur].values[0]
            node, langkah = 0, []
            while pohon.children_left[node] != -1:
                fi, thr = pohon.feature[node], pohon.threshold[node]
                nama_f = fitur[fi]
                kiri = x[fi] <= thr
                langkah.append(f'<div class="stepr" style="animation-delay:{len(langkah) * 90}ms"><span class="k">TANYA {len(langkah) + 1}</span>'
                               f'<span class="t">Apakah <b>{nama_f}</b> ≤ <b>{thr:.2f}</b>? Pasien punya <b>{x[fi]:g}</b> → '
                               f'<b style="color:{LIME if kiri else AMBER}">{"ya" if kiri else "tidak"}</b></span></div>')
                node = pohon.children_left[node] if kiri else pohon.children_right[node]
            v = pohon.value[node][0]
            p_leaf = float(v[-1] / v.sum()) if v.sum() > 0 else 0.0
            warna_leaf = PINK if p_leaf > .5 else CYAN
            html('<div class="path">' + "".join(langkah) +
                 f'<div class="leaf" style="background:{warna_leaf};animation-delay:{len(langkah) * 90}ms">'
                 f'Keputusan pohon #{no}: {p_leaf:.0%} pasien serupa berisiko tinggi → {"Risiko tinggi" if p_leaf > .5 else "Risiko rendah"}</div></div>')


html('<div class="foot">Dibuat dengan ♥ oleh Kelompok 3 · Final Project Data Mining dan Visualisasi</div>')
