import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Load Data Asli
# Pastikan file CSV sudah ada di folder yang sama dengan script ini
csv_file = "Salary_Data_Based_country_and_race.csv"

if not os.path.exists(csv_file):
    print(f"❌ Error: File {csv_file} tidak ditemukan!")
    print("Silakan download dari Kaggle dan letakkan di folder ini.")
else:
    print(f"✅ Membaca data dari {csv_file}...")
    df = pd.read_csv(csv_file)
    
    # Cleaning: Hapus baris yang kosong (NaN) agar tidak error
    df = df.dropna()

    # 2. Definisi Kolom (Sesuai model_service.py Anda)
    NUMERIC_FEATURES = ["Age", "Years_of_Experience"]
    CATEGORICAL_FEATURES = ["Gender", "Education_Level", "Job_Title", "Country", "Race"]
    
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df['Salary']

    print("🛠️ Membangun Pipeline Preprocessing...")
    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ]
    )

    # Menyatukan ke dalam Pipeline utama
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    print("🚀 Melatih Model Random Forest (Data Asli)...")
    pipeline.fit(X, y)

    # 3. Simpan Model dan Metadata (Wajib untuk Vertix)
    metadata = {
        "problem_type": "regression",
        "feature_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": "Salary"
    }

    model_dir = os.path.join("app", "static", "models")
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(pipeline, os.path.join(model_dir, "salary_prediction_model.pkl"))
    joblib.dump(metadata, os.path.join(model_dir, "model_metadata.pkl"))

    print("✨ SUKSES! Model asli sudah siap digunakan di Dashboard.")
    print("Sekarang jalankan: python run.py")