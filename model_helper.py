import json
import pickle
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, Dropout, Flatten, Dense, SpatialDropout1D
def build_cnn_model_lokal(vocab_size, max_length, embedding_dim=100):
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
        SpatialDropout1D(0.3),          
        Conv1D(filters=100, kernel_size=2, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),                   # ← ubah dari 0.5
        Flatten(),
        Dense(64, activation='relu'),   # ← ubah dari 500 → 64
        Dropout(0.5),                   # ← tambah ini
        Dense(1, activation='sigmoid')
    ])
    return model


@st.cache_resource
def load_deep_learning_assets():
    """Memuat arsitektur, membangun input shape, dan mengunci bobot model"""
    # 1. Muat Konfigurasi Parameter
    with open('config_model.json', 'r') as f:
        config = json.load(f)
    
    v_size = config['vocab_general']
    m_length = config['maxlen_general']
    
    # 2. Memanggil Arsitektur Model
    model = build_cnn_model_lokal(vocab_size=v_size, max_length=m_length)
    model.build(input_shape=(None, m_length))
    
    # 3. Menambahkan bobot h5
    model.load_weights('cnn_sentimen_model_kasus2.h5')
    
    # 4. Muat Tokenizer
    with open('tokenizer_general.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
        
    return model, tokenizer, config
