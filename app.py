import streamlit as st
import pickle
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ======================
# LOAD MODEL & FILE PENDUKUNG
# ======================
@st.cache_resource
def load_resources():
    with open('naive_bayes_model.pkl', 'rb') as f:
        nb_model = pickle.load(f)

    with open('svm_model.pkl', 'rb') as f:
        svm_model = pickle.load(f)

    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    # Load stopword
    with open('stopword.txt', 'r', encoding='utf-8') as f:
        stopwords = set([line.strip() for line in f])

    # Load lexicon positif & negatif
    with open('positif.txt', 'r', encoding='utf-8') as f:
        positif_words = set([line.strip() for line in f])

    with open('negatif.txt', 'r', encoding='utf-8') as f:
        negatif_words = set([line.strip() for line in f])
    
    return nb_model, svm_model, vectorizer, stopwords, positif_words, negatif_words

nb_model, svm_model, vectorizer, stopwords, positif_words, negatif_words = load_resources()

# ======================
# PREPROCESSING
# ======================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # hapus angka dan simbol
    tokens = text.split()
    tokens = [word for word in tokens if word not in stopwords]
    return ' '.join(tokens)

# ======================
# FUNGSI PREDIKSI HYBRID
# ======================
def predict_sentiment(text, threshold=0.6, model_choice='Naive Bayes'):
    clean_text = preprocess_text(text)
    vectorized = vectorizer.transform([clean_text])

    if model_choice == 'Naive Bayes':
        probs = nb_model.predict_proba(vectorized)[0]
        labels = nb_model.classes_
    else:
        # Untuk SVM, gunakan decision function sebagai pengganti probabilitas
        decision = svm_model.decision_function(vectorized)[0]
        # Konversi ke probabilitas (approximasi)
        probs = 1 / (1 + np.exp(-decision))
        # Normalisasi agar total probabilitas = 1
        probs = np.exp(probs) / np.sum(np.exp(probs))
        labels = svm_model.classes_

    # Ambil hasil model
    max_prob = max(probs)
    pred_label = labels[probs.argmax()]

    # Jika confidence rendah → cek lexicon
    if max_prob < threshold:
        pos_count = sum(1 for word in clean_text.split() if word in positif_words)
        neg_count = sum(1 for word in clean_text.split() if word in negatif_words)

        if pos_count > neg_count:
            pred_label = 'positif'
        elif neg_count > pos_count:
            pred_label = 'negatif'
        else:
            pred_label = 'netral'

    return pred_label, probs

# ======================
# STREAMLIT UI
# ======================
st.title("Analisis Sentimen Aplikasi Lightroom dengan Algoritma SVM & Naive Bayes")

# Sidebar for settings
with st.sidebar:
    st.header("Pengaturan Model")
    model_choice = st.selectbox("Pilih Model:", ["Naive Bayes", "SVM"])
    threshold_val = st.slider("Threshold Confidence", 0.0, 1.0, 0.6, 0.01)
    st.markdown("""
    **Keterangan:**
    - Threshold menentukan kapan sistem akan menggunakan lexicon
    - Nilai lebih tinggi berarti lebih bergantung pada model
    """)

# Main content
text_input = st.text_area("Masukkan teks untuk analisis:", height=150, 
                         placeholder="Ketik atau tempel teks Anda di sini...")

if st.button("Analisis Sentimen", type="primary"):
    if text_input.strip():
        label, probs = predict_sentiment(text_input, threshold_val, model_choice)
        
        # Create a dictionary of probabilities
        prob_dict = dict(zip(['negatif', 'netral', 'positif'], [round(p*100, 1) for p in probs]))
        
        # Display results in columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Hasil Prediksi")
            # Color-coded label
            if label == 'positif':
                st.success(f"Sentimen: {label.upper()} 👍")
            elif label == 'negatif':
                st.error(f"Sentimen: {label.upper()} 👎")
            else:
                st.info(f"Sentimen: {label.upper()} 😐")
            
            st.write(f"Model yang digunakan: **{model_choice}**")
            st.write(f"Threshold confidence: **{threshold_val}**")
        
        with col2:
            st.subheader("Distribusi Probabilitas")
            # Display as a bar chart
            fig, ax = plt.subplots(figsize=(10, 4))
            colors = ['#ff6b6b', '#ffd166', '#06d6a0']  # red, yellow, green
            bars = ax.barh(list(prob_dict.keys()), list(prob_dict.values()), color=colors)
            
            # Add percentage labels
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                        f'{width}%', ha='left', va='center')
            
            ax.set_xlim(0, 100)
            ax.set_xticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            st.pyplot(fig, use_container_width=True)
        
        # Detailed probability table
        st.subheader("Detail Probabilitas")
        prob_df = pd.DataFrame({
            'Sentimen': ['Negatif', 'Netral', 'Positif'],
            'Probabilitas (%)': [prob_dict['negatif'], prob_dict['netral'], prob_dict['positif']],
            'Keterangan': ['Tidak Puas', 'Biasa saja', 'Puas']
        })
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
        
        # Confidence indicator
        max_prob = max(probs)
        st.write(f"**Tingkat Keyakinan Model:** {max_prob*100:.1f}%")
        st.progress(int(max_prob * 100))
        
    else:

        st.warning("Mohon masukkan teks untuk dianalisis.")
