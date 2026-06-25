import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def download_nltk_resources():
    """Mengunduh pustaka NLTK secara lokal agar aplikasi tidak crash"""
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)


def fungsi_preprocessing_teks(text):
    """Pipeline pembersihan teks ulasan pakaian"""
    # 1. Case Folding
    text = str(text).lower()
    
    # 2. Noise Removal
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Tokenisasi
    tokens = text.split()
    
    # 4. Stopword Removal (Pertahankan kata 'not')
    stop_words = set(stopwords.words('english'))
    stop_words.discard('not')
    tokens_clean = [word for word in tokens if word not in stop_words]
    
    # 5. Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens_lemma = [lemmatizer.lemmatize(word) for word in tokens_clean]
    
    # Gabungkan kembali menjadi satu string kalimat
    return ' '.join(tokens_lemma)