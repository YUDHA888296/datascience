import joblib
import os

# Menentukan lokasi file model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'static', 'models', 'model_random_forest.pkl')

# Memuat model ke dalam memori
try:
    model = joblib.load(MODEL_PATH)
    print("Model Random Forest berhasil di-load!")
except Exception as e:
    print(f"Gagal memuat model: {e}")
    model = None

# Fungsi untuk memproses input dari web dan melakukan prediksi
def prediksi_bunga(features):
    if model is None:
        return "Error: Model tidak ditemukan."
    
    # Melakukan prediksi (fitur input harus berupa array 2D)
    hasil_prediksi = model.predict([features])[0]
    
    # Mengonversi angka hasil prediksi (0, 1, 2) menjadi nama bunga
    kategori = ['Iris Setosa', 'Iris Versicolor', 'Iris Virginica']
    return kategori[hasil_prediksi]