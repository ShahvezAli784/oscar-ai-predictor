"""Streamlit UI for the Oscar Winner Predictor.

Uses the model trained by `python main.py` via PredictionPipeline
(no retraining on every UI interaction, unlike the original prototype).

Run with:
    streamlit run app_streamlit.py
"""
import pandas as pd
import streamlit as st

from src.oscar_predictor.pipeline.prediction_pipeline import (
    PredictionPipeline,
    PredictionInput,
)

st.set_page_config(page_title="Oscar Predictor", page_icon="🏆", layout="centered")


@st.cache_resource
def load_pipeline():
    return PredictionPipeline()


@st.cache_data
def load_reference_data():
    df = pd.read_csv("data/movie_metadata.csv")
    genres = sorted({g for row in df["genres"].dropna().str.split("|") for g in row})
    countries = sorted(df["country"].dropna().unique())
    return genres, countries


st.title("🏆 Oscar Winner Predictor")
st.write("Predicts a movie's probability of winning an Oscar based on its metadata.")

try:
    pipeline = load_pipeline()
    model_ready = True
except Exception:
    model_ready = False
    st.error("Model artifacts not found. Run `python main.py` to train the model first.")

genres, countries = load_reference_data()

st.subheader("🎬 Enter Movie Details")
rating = st.slider("IMDb Rating", 0.0, 10.0, 7.5)
budget = st.number_input("Budget (USD)", min_value=1_000, max_value=500_000_000, value=50_000_000)
runtime = st.number_input("Runtime (Minutes)", min_value=60, max_value=300, value=120)
year = st.number_input("Release Year", min_value=1920, max_value=2026, value=2024)
genre = st.selectbox("Primary Genre", genres)
country = st.selectbox("Country", countries)

if st.button("🎖️ Predict Oscar Chance") and model_ready:
    input_data = PredictionInput(
        imdb_score=rating,
        budget=budget,
        duration=runtime,
        title_year=year,
        genre=genre,
        country=country,
    )
    result = pipeline.predict(input_data)
    st.success(f"🏆 Oscar Winning Probability: **{result['winner_probability']}%**")

st.info("📌 Prediction is based on historical movie metadata and Oscar award patterns.")
