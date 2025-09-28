import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import folium
from streamlit_folium import folium_static
import requests

# 1. Load Model
@st.cache_data
def load_model():
    try:
        model, preproc_info, label_map = joblib.load("rf_model_kampus_full_aqicn.pkl")
        return model, preproc_info, label_map
    except:
        return None, None, None

model, preproc_info, label_map = load_model()
MODEL_READY = model is not None

# 2. Lokasi Kampus
KAMPUS = {
    'Universitas Airlangga Kampus A': (-7.265144, 112.758629),
    'Universitas Airlangga Kampus B': (-7.272222, 112.758333),
    'Universitas Airlangga Kampus C': (-7.266944, 112.785278)
}

# 3. Ambil Data Realtime AQICN
TOKEN = "05a0a5aa021722904d762376f7bab1a79a01083c"

def fetch_aqicn(lat, lon):
    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={TOKEN}"
    resp = requests.get(url).json()
    if resp.get("status") != "ok":
        st.error(f"Gagal ambil data AQICN: {resp}")
        return None
    data = resp["data"]
    iaqi = data.get("iaqi", {})
    return {
        "PM2.5": iaqi.get("pm25", {}).get("v", 0),
        "PM10": iaqi.get("pm10", {}).get("v", 0),
        "CO": iaqi.get("co", {}).get("v", 0),
        "Suhu": iaqi.get("t", {}).get("v", 0),
        "Kelembaban": iaqi.get("h", {}).get("v", 0),
        "Waktu": data["time"]["s"]
    }

# 4. Label & rekomendasi
def _label_from_pm25(pm25):
    if pm25 < 15:
        return 'Aman'
    elif pm25 < 35:
        return 'Waspada'
    elif pm25 < 55:
        return 'Tidak Aman bagi Rentan'
    else:
        return 'Tidak Aman'

def _aktivitas_rekomendasi(label):
    if label == "Aman":
        return ("""
            ✅ **SEMUA AKTIVITAS AMAN**
            - Diskusi kelompok di taman kampus
            - Kegiatan UKM yang melibatkan aktivitas fisik (futsal, basket, voli)
            - Kegaiatan akademik di lapangan terbuka
            - Olahraga luar ruangan bebas dilakukan
            - Bersepeda, jogging, bermain di taman aman
            - Tidak perlu pembatasan aktivitas
            """)
    elif label == "Waspada":
        return ("""
            ⚠️ **HATI-HATI**
            - Aktivitas ringan-sedang masih boleh dilakukan
            - Pilih tempat teduh untuk diskusi luar ruangan di kampus
            - Jalan santai, bersepeda ringan, atau olahraga pagi/sore
            - Kelompok rentan perlu berhati-hati
            - Hindari aktivitas berat berkepanjangan
            """)
    elif label == "Tidak Aman bagi Rentan":
        return ("""
            🚫 **BATASI AKTIVITAS**
            - Kelompok rentan (anak-anak, lansia, dan penderita asma/penyakit paru) sebaiknya di dalam ruangan
            - Diskusi atau kegiatan kelompok di kampus, sebaiknya di ruangan dengan ventilasi baik
            - Bagi yang sehat, aktivitas ringan masih bisa dilakukan
            - Gunakan masker jika harus keluar
            """)
    elif label == "Tidak Aman":
        return ("""
            ❌ **HINDARI AKTIVITAS LUAR**
            - Semua orang sebaiknya di dalam ruangan
            - Tidak dianjurkan ada kegiatan akademik di lapangan terbuka
            - Gunakan air purifier jika memungkinkan
            - Tunda aktivitas luar yang tidak penting
            - Jika terpaksa, gunakan pelindung pernapasan yang sesuai dan batasi waktu di luar seminimal mungkin
            """)
    return "Label tidak dikenali."

# 5. Prediksi
def predict_quality(features):
    X = np.array([features[feat] for feat in ['PM2.5','PM10','CO','Suhu','Kelembaban']]).reshape(1,-1)
    X_scaled = preproc_info['scaler'].transform(X)
    pred_idx = model.predict(X_scaled)[0]
    probs = model.predict_proba(X_scaled)[0]
    label = [k for k,v in label_map.items() if v==pred_idx][0]
    confidence = probs[pred_idx]
    return label, confidence

# 6. Streamlit UI
st.set_page_config(page_title="Sistem Kualitas Udara Kampus", layout="wide")
st.title("🌫️ Sistem Deteksi Kualitas Udara Universitas Airlangga")
st.markdown("Monitor kualitas udara realtime di Universitas Airlangga Kampus A/B/C")

# Sidebar: Pilih kampus
kampus_selected = st.sidebar.selectbox("Pilih Kampus", list(KAMPUS.keys()))
lat, lon = KAMPUS[kampus_selected]

# Tombol ambil data realtime
if st.sidebar.button("📡 Ambil Data Realtime AQICN"):
    data = fetch_aqicn(lat, lon)
    if data:
        data['Provinsi'] = "Jawa Timur"
        data['Kabupaten'] = "Surabaya"
        data['Kampus'] = kampus_selected
        data['Label'] = _label_from_pm25(data["PM2.5"])
        data['Rekomendasi'] = _aktivitas_rekomendasi(data['Label'])
        st.session_state['current_data'] = data

# 7. Tampilkan Hasil
if 'current_data' in st.session_state:
    data = st.session_state['current_data']
    
    st.header(f"📊 Hasil Analisis: {data['Kampus']}")
    
    # Metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("PM2.5", f"{data['PM2.5']:.1f} μg/m³")
    col2.metric("PM10", f"{data['PM10']:.1f} μg/m³")
    col3.metric("CO", f"{data['CO']:.1f} ppm")
    col4.metric("Suhu", f"{data['Suhu']:.1f} °C")
    col5.metric("Kelembaban", f"{data['Kelembaban']:.1f}%")
    
    # Grafik
    fig, ax = plt.subplots(figsize=(10,4))
    parameters = ['PM2.5','PM10','CO','Suhu','Kelembaban']
    values = [data[p] for p in parameters]
    pm25_level = data['Label']
    color_map = {'Aman':'green','Waspada':'yellow','Tidak Aman bagi Rentan':'orange','Tidak Aman':'red'}
    colors = [color_map.get(pm25_level,'gray')] + ['lightgray']*4
    bars = ax.bar(parameters, values, color=colors, alpha=0.7)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f'{val:.1f}', ha='center', va='bottom', fontweight='bold')
    st.pyplot(fig)
    
    # Peta
    st.subheader("🗺️ Peta Lokasi")
    m = folium.Map(location=[lat, lon], zoom_start=15)
    folium.Marker([lat, lon], popup=f"{data['Kampus']}\nPM2.5: {data['PM2.5']:.1f}", tooltip="Lokasi Kampus").add_to(m)
    folium_static(m)
    
    # Prediksi & Rekomendasi
    st.header("💡 Rekomendasi Aktivitas")
    features = {k:data[k] for k in ['PM2.5','PM10','CO','Suhu','Kelembaban','Provinsi']}
    try:
        if MODEL_READY:
            label, confidence = predict_quality(features)
        else:
            label = data['Label']
            confidence = 0.8
        emoji_map = {'Aman':'🟢','Waspada':'🟡','Tidak Aman bagi Rentan':'🟠','Tidak Aman':'🔴'}
        emoji = emoji_map.get(label,'⚪')
        st.markdown(f"## {emoji} LEVEL: {label}")
        if MODEL_READY:
            st.write(f"*Tingkat kepercayaan: {confidence:.1%}*")
        st.info(data['Rekomendasi'])
    except Exception as e:
        st.error(f"Error prediksi: {e}")

st.header("Note:")
st.markdown("Semua informasi yang ditampilkan bisa saja kurang akurat.")
st.markdown("Harap crosscheck terlebih dahulu.")
