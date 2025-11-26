import streamlit as st
import joblib
import pandas as pd
import re
import numpy as np

# Import Sastrawi (Wajib sama dengan Colab)
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory, StopWordRemover, ArrayDictionary
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Analisis Sentimen Genshin Impact",
    page_icon="⚔️",
    layout="centered"
)

# --- 1. INISIALISASI PREPROCESSING (SAMA PERSIS DENGAN COLAB) ---
# Agar loading cepat, kita inisialisasi tools Sastrawi di sini sekali saja

@st.cache_resource
def load_sastrawi_tools():
    # A. Setup Smart Stopword (Jangan hapus kata negasi)
    factory = StopWordRemoverFactory()
    default_stopwords = factory.get_stop_words()
    
    # Kata yang DIKECUALIKAN (Tidak boleh dihapus)
    excluded_stopwords = [
        'tidak', 'bukan', 'jangan', 'kurang', 'tapi', 'tetapi', 
        'belum', 'agak', 'cukup', 'nggak', 'gak', 'kagak'
    ]
    
    # Hapus kata excluded dari daftar stopword bawaan
    final_stopwords = [word for word in default_stopwords if word not in excluded_stopwords]
    
    # Buat remover baru
    dictionary = ArrayDictionary(final_stopwords)
    stop_remover = StopWordRemover(dictionary)
    
    # B. Setup Stemmer
    stem_factory = StemmerFactory()
    stemmer = stem_factory.create_stemmer()
    
    return stop_remover, stemmer

stop_remover, stemmer = load_sastrawi_tools()

# --- 2. FUNGSI PREPROCESSING TEKS ---
def clean_text(text):
    """
    Membersihkan teks input user sama persis seperti saat training di Colab.
    """
    if not isinstance(text, str):
        return ""
        
    # Hapus URL, mention, hashtag, dan karakter aneh
    text = re.sub(r"http\S+|www\S+|@\S+|#\S+|[^a-zA-Z\s]", '', text)
    text = text.lower().strip()
    
    # Hapus spasi berlebih
    text = ' '.join(text.split())
    
    if text == "":
        return ""
        
    try:
        # Stopword Removal (Smart)
        text = stop_remover.remove(text)
        # Stemming
        text = stemmer.stem(text)
    except Exception as e:
        st.warning(f"Terjadi kesalahan saat preprocessing: {e}")
        
    return text

# --- 3. LOAD MODEL & VECTORIZER ---
@st.cache_resource
def load_model():
    try:
        # Pastikan nama file sesuai dengan yang didownload dari Colab
        model = joblib.load('rf_genshin_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("❌ File model tidak ditemukan! Pastikan 'rf_genshin_model.pkl' dan 'tfidf_vectorizer.pkl' ada di folder yang sama dengan app.py")
        return None, None

# --- MAIN UI (TAMPILAN WEB) ---
def main():
    st.title("⚔️ Analisis Sentimen Genshin Impact")
    st.markdown("""
    Aplikasi ini menggunakan **Random Forest** (Akurasi ~81%) untuk mendeteksi sentimen ulasan.
    *Logika Smart Stopword aktif: Kata 'tidak', 'bukan', 'jangan' akan diperhitungkan.*
    """)
    
    model, tfidf = load_model()
    
    if model and tfidf:
        st.write("---")
        # Input User
        user_input = st.text_area("Masukkan Ulasan Anda:", height=100, placeholder="Contoh: Grafiknya bagus tapi gachanya ampas banget min...")
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            predict_btn = st.button("🔍 Analisis Sentimen", type="primary")
            
        if predict_btn and user_input:
            with st.spinner('Sedang memproses...'):
                # A. Preprocessing
                processed_text = clean_text(user_input)
                
                # B. Vectorization
                # Transform mengubah teks jadi angka sesuai kamus 5000 kata yang sudah dipelajari
                text_vector = tfidf.transform([processed_text])
                
                # C. Prediksi
                prediction = model.predict(text_vector)[0]
                probabilities = model.predict_proba(text_vector)[0]
                
                # Ambil confidence score
                if prediction == 'Positif':
                    confidence = probabilities[1]
                else:
                    confidence = probabilities[0]
                
                # D. Tampilkan Hasil
                st.write("---")
                
                # Layout Hasil
                res_col1, res_col2 = st.columns(2)
                
                with res_col1:
                    st.subheader("Hasil Prediksi:")
                    if prediction == 'Positif':
                        st.success(f"### 😊 POSITIF")
                    else:
                        st.error(f"### 😡 NEGATIF")
                        
                with res_col2:
                    st.subheader("Keyakinan Model:")
                    st.metric(label="Confidence Score", value=f"{confidence*100:.2f}%")
                    st.progress(float(confidence))
                
                # E. Detail Teknis (Opsional - Bagus untuk demo dosen)
                with st.expander("ℹ️ Lihat Detail Preprocessing (Logika Model)"):
                    st.text("1. Teks Asli:")
                    st.info(user_input)
                    
                    st.text("2. Teks Bersih (Stemmed & Smart Stopword):")
                    # Tampilkan ini untuk membuktikan kata 'tidak' tidak hilang
                    st.warning(processed_text) 
                    
                    st.text("3. Probabilitas Raw:")
                    st.json({
                        "Negatif": f"{probabilities[0]*100:.2f}%",
                        "Positif": f"{probabilities[1]*100:.2f}%"
                    })

if __name__ == "__main__":
    main()