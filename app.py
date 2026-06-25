import streamlit as st
from tensorflow.keras.preprocessing.sequence import pad_sequences

# IMPORT FUNGSI 
from preprocessing import download_nltk_resources, fungsi_preprocessing_teks
from model_helper import load_deep_learning_assets

# ====================================================================
#  KONFIGURASI HALAMAN & TAMPILAN
# ====================================================================
st.set_page_config(
    page_title="Sentimen Analisis E-Commerce",
    page_icon="🛍️",
    layout="centered"
)

st.markdown("""
    <style>
    .main { background-color: #fcfcfc; }
    .stButton>button {
        width: 100%; background-color: #1E3A8A; color: white;
        border-radius: 8px; height: 3em; font-weight: bold;
    }
    .stButton>button:hover { background-color: #3B82F6; color: white; }
    .metric-box {
        padding: 15px; border-radius: 10px;
        background-color: #f3f4f6; border: 1px solid #e5e7eb;
    }
    </style>
""", unsafe_allow_html=True)

# Eksekusi pemuatan otomatis lewat modul eksternal
download_nltk_resources()
model, tokenizer, config = load_deep_learning_assets()
maxlen_general = config['maxlen_general']

# ====================================================================
#  DESAIN ANTARMUKA / UI DESIGN
# ====================================================================
st.title("🛍️ E-Commerce Review Sentiment Analyzer")
st.caption("Aplikasi Kecerdasan Buatan Berbasis 1D Convolutional Neural Network (CNN) untuk Klasifikasi Opini Pelanggan.")
st.write("---")

st.markdown("##### **Masukkan Teks Ulasan Pakaian (Bahasa Inggris):**")
user_input = st.text_area(
    label="Input Teks",
    placeholder="Contoh: I love this dress! The fabric is so soft and it fits perfectly on me...",
    height=120,
    label_visibility="collapsed"
)

tombol_analisis = st.button("Analisis Sentimen Ulasan")

# ====================================================================
#  PIPELINE INFERENSI
# ====================================================================
if tombol_analisis:
    if user_input.strip() == "":
        st.warning("⚠️ Mohon ketikkan teks ulasan terlebih dahulu sebelum menekan tombol!")
    else:
        with st.spinner("Sedang memproses logika jaringan saraf tiruan..."):
            
            # 1. Jalankan teks cleaning dari file preprocessing.py
            teks_bersih = fungsi_preprocessing_teks(user_input)
            
            # 2. Ubah teks menjadi urutan angka indeks
            urutan_angka = tokenizer.texts_to_sequences([teks_bersih])
            
            # 3. Terapkan Padding
            input_siap_cnn = pad_sequences(urutan_angka, maxlen=maxlen_general, padding='post', truncating='post')
            
            # 4. Prediksi lewat model CNN
            probabilitas = model.predict(input_siap_cnn, verbose=0)[0][0]
            
            # 5. Tampilkan Hasil Output secara Visual
            st.write("### **Hasil Analisis Model:**")
            
            if probabilitas > 0.5:
                tingkat_keyakinan = probabilitas * 100
                st.success(f"### SENTIMEN POSITIF (Pujian / Rekomendasi)")
                st.markdown(f"Model memprediksi ulasan ini berkonotasi **PUJIAN** dengan tingkat kepastian sebesar **{tingkat_keyakinan:.2f}%**.")
            else:
                tingkat_keyakinan = (1 - probabilitas) * 100
                st.error(f"### SENTIMEN NEGATIF (Keluhan / Kekecewaan)")
                st.markdown(f"Model memprediksi ulasan ini berkonotasi **KELUHAN** dengan tingkat kepastian sebesar **{tingkat_keyakinan:.2f}%**.")
            
            st.write("---")
            
            # ================================================================
            #  TRANSPARANSI PIPELINE
            # ================================================================
            with st.expander("🔍 Lihat Detail Pemrosesan Internal Model (Pipeline Log)"):
                st.markdown("Berikut adalah transformasi data teks Anda dari data mentah hingga dimengerti oleh arsitektur CNN:")
                st.info(f"**1. Teks Asli Pengguna:**\n*{user_input}*")
                st.info(f"**2. Hasil Text Preprocessing:**\n*{teks_bersih if teks_bersih else '[Teks kosong setelah dibersihkan]'}*")
                st.info(f"**3. Representasi Integer Encoding:**\n{urutan_angka[0]}")
                st.info(f"**4. Hasil Akhir Post-Padding (Input CNN Dimensi {input_siap_cnn.shape}):**\n{list(input_siap_cnn[0])}")