import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

print("Memulai pelatihan model secara lokal...")

# 1. Membuat data dummy gaji untuk pelatihan
# (Anggap ini adalah data yang Anda gunakan di Colab sebelumnya)
# Fitur: years_experience, job_level, education_level
data = {
    'years_experience': [1, 2, 3, 5, 7, 10, 15],
    'job_level': [1, 1, 2, 3, 4, 5, 5],        # 1: Junior, 5: Executive
    'education_level': [1, 2, 2, 3, 3, 4, 4],  # 1: SMA, 2: D3, 3: S1, 4: S2
    'salary': [4000000, 5000000, 7000000, 12000000, 18000000, 30000000, 45000000]
}
df = pd.DataFrame(data)

# Memisahkan input (X) dan target (y)
X = df[['years_experience', 'job_level', 'education_level']]
y = df['salary']

# 2. Melatih Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)
print("Model berhasil dilatih menggunakan versi lokal!")

# 3. Menyimpan Model ke folder Framework Vertix
# Pastikan folder app/static/models/ sudah ada
save_path = os.path.join('app', 'static', 'models', 'model.pkl') 

# Membuat folder jika belum ada
os.makedirs(os.path.dirname(save_path), exist_ok=True)

joblib.dump(model, save_path)
print(f"Model berhasil disimpan di: {save_path}")
print("Selesai! Sekarang Anda bisa menjalankan 'python run.py'")