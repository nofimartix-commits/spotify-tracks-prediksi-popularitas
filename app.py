import streamlit as st
import sys
import subprocess

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "joblib==1.5.3"
])

import joblib
import pandas as pd

st.set_page_config(page_title="Prediksi Popularitas Lagu", page_icon="🎵", layout="centered")
st.title("🎵 Prediksi Popularitas Lagu Spotify")
st.write("Masukkan karakteristik audio lagu untuk memperkirakan skor popularitas (0–100).")

@st.cache_resource
def load_model():
    return joblib.load("spotify_popularity_model.joblib")

model = load_model()

with st.form("prediction_form"):
    st.subheader("Karakteristik lagu")
    duration_ms = st.number_input("Durasi (milidetik)", min_value=1, value=210000, step=1000)
    explicit = st.selectbox("Explicit", ["False", "True"])
    danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
    energy = st.slider("Energy", 0.0, 1.0, 0.5)
    key = st.selectbox("Key", list(range(12)), index=0)
    loudness = st.number_input("Loudness (dB)", value=-7.0, min_value=-60.0, max_value=5.0)
    mode = st.selectbox("Mode", [0, 1], format_func=lambda x: "Minor (0)" if x == 0 else "Major (1)")
    speechiness = st.slider("Speechiness", 0.0, 1.0, 0.1)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.3)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
    liveness = st.slider("Liveness", 0.0, 1.0, 0.2)
    valence = st.slider("Valence", 0.0, 1.0, 0.5)
    tempo = st.number_input("Tempo (BPM)", min_value=0.0, max_value=250.0, value=120.0)
    time_signature = st.selectbox("Time signature", [3, 4, 5])
    track_genre = st.text_input("Genre (contoh: pop, rock, acoustic)", value="pop").strip().lower()
    submitted = st.form_submit_button("Prediksi popularitas")

if submitted:
    row = pd.DataFrame([{
        "duration_ms": duration_ms,
        "explicit": explicit,
        "danceability": danceability,
        "energy": energy,
        "key": key,
        "loudness": loudness,
        "mode": mode,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "time_signature": time_signature,
        "track_genre": track_genre
    }])
    prediction = float(model.predict(row)[0])
    prediction = max(0.0, min(100.0, prediction))
    st.metric("Perkiraan skor popularitas", f"{prediction:.1f} / 100")
    st.caption("Hasil merupakan estimasi model, bukan skor resmi Spotify.")
