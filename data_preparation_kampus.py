import pandas as pd
import numpy as np
import requests
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# CONFIG
TOKEN = "05a0a5aa021722904d762376f7bab1a79a01083c"

# Lokasi kampus (Surabaya)
KAMPUS = {
    'Universitas Airlangga Kampus A': (-7.265144, 112.758629),
    'Universitas Airlangga Kampus B': (-7.272222, 112.758333),
    'Universitas Airlangga Kampus C': (-7.266944, 112.785278)
}

# FETCH DATA AQICN
def fetch_aqicn(lat, lon):
    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={TOKEN}"
    resp = requests.get(url).json()
    if resp.get("status") != "ok":
        print(f"⚠️ Gagal fetch data untuk {lat},{lon}: {resp}")
        return None
    d = resp["data"]
    iaqi = d.get("iaqi", {})
    return {
        "PM2.5": iaqi.get("pm25", {}).get("v", 0),
        "PM10": iaqi.get("pm10", {}).get("v", 0),
        "CO": iaqi.get("co", {}).get("v", 0),
        "Suhu": iaqi.get("t", {}).get("v", 0),
        "Kelembaban": iaqi.get("h", {}).get("v", 0),
        "Waktu": d["time"]["s"]
    }

# LABEL & REKOMENDASI
def label_from_pm25(pm25):
    if pm25 < 15:
        return 'Aman'
    elif pm25 < 35:
        return 'Waspada'
    elif pm25 < 55:
        return 'Tidak Aman bagi Rentan'
    else:
        return 'Tidak Aman'

def aktivitas_rekomendasi(label):
    if label == "Aman":
        return "Semua aktivitas luar ruangan bebas."
    elif label == "Waspada":
        return "Aktivitas boleh, tapi jangan terlalu berat."
    elif label == "Tidak Aman bagi Rentan":
        return "Kelompok rentan sebaiknya batasi aktivitas luar."
    elif label == "Tidak Aman":
        return "Hindari aktivitas luar ruangan."
    return "Label tidak dikenali."

# CREATE DATAFRAME DARI API
def create_dataset_from_aqicn():
    rows = []
    print("🔹 Mengambil data AQICN untuk semua kampus...")
    for i, (kampus, (lat, lon)) in enumerate(KAMPUS.items(), 1):
        data = fetch_aqicn(lat, lon)
        if data is None:
            continue
        row = {
            "PM2.5": data["PM2.5"],
            "PM10": data["PM10"],
            "CO": data["CO"],
            "Suhu": data["Suhu"],
            "Kelembaban": data["Kelembaban"],
            "Kabupaten": "Surabaya",
            "Kampus": kampus,
            "Label": label_from_pm25(data["PM2.5"]),
            "Rekomendasi": aktivitas_rekomendasi(label_from_pm25(data["PM2.5"])),
            "Waktu": data["Waktu"]
        }
        rows.append(row)
        print(f"Iterasi {i}/{len(KAMPUS)}: {kampus}")
    df = pd.DataFrame(rows)
    print("✅ Data berhasil dikumpulkan:")
    print(df.head())
    return df

# TRAINING RANDOM FOREST
def train_model(df):
    numeric_features = ['PM2.5','PM10','CO','Suhu','Kelembaban']
    X = df[numeric_features].astype(float).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    label_map = {label: idx for idx, label in enumerate(df['Label'].unique())}
    y = df['Label'].map(label_map).values

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_scaled, y)

    preproc_info = {'scaler': scaler, 'numeric_features': numeric_features}
    return clf, preproc_info, label_map

# MAIN
if __name__ == "__main__":
    df = create_dataset_from_aqicn()
    model, preproc_info, label_map = train_model(df)
    joblib.dump((model, preproc_info, label_map), "rf_model_kampus_full_aqicn.pkl")
    print("✅ Model berhasil dibuat dan disimpan sebagai rf_model_kampus_full_aqicn.pkl")
