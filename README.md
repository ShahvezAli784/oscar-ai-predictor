# 🏆 Oscar Winner Prediction — End-to-End ML System

Production-ready machine learning system that predicts the probability of a movie
winning an Oscar, based on IMDb metadata (rating, budget, runtime, genre, country)
merged with historical Academy Award records.

Built with a modular training pipeline, MLflow experiment tracking, a FastAPI
inference service, Docker containerization, and an optional Streamlit UI.

## Project Structure

```
oscar-ai-predictor/
├── src/oscar_predictor/
│   ├── logger.py                  # centralized logging
│   ├── exception.py                # custom exception wrapper
│   ├── config/
│   │   ├── constants.py            # static paths
│   │   └── configuration.py        # config.yaml -> typed config entities
│   ├── entity/config_entity.py     # dataclasses for pipeline configs
│   ├── components/
│   │   ├── data_ingestion.py       # merges IMDb + Oscar datasets
│   │   ├── data_transformation.py  # feature engineering
│   │   └── model_trainer.py        # trains model, logs to MLflow
│   ├── pipeline/
│   │   ├── training_pipeline.py    # orchestrates training end-to-end
│   │   └── prediction_pipeline.py  # loads model, serves predictions
│   └── utils/common.py             # yaml/pickle/directory helpers
├── config/config.yaml              # all paths & hyperparameters
├── data/                           # source CSVs
├── artifacts/                      # generated: merged data, model, features, mlruns
├── notebook/notebook.ipynb         # original EDA/prototyping notebook
├── main.py                        # entrypoint: run training pipeline
├── api.py                         # FastAPI inference service
├── schemas.py                     # Pydantic request/response models
├── app_streamlit.py               # optional interactive UI
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── setup.py
└── .gitignore
```

## How It Works

1. **Data Ingestion** — merges `movie_metadata.csv` (IMDb) with `the_oscar_award.csv`
   on movie title + year.
2. **Data Transformation** — engineers `log_budget`, one-hot encodes primary genre
   and top-5 countries (rest bucketed as `Other`), saves the exact feature-column
   order used at inference time.
3. **Model Trainer** — trains a `RandomForestClassifier` (class-balanced), logs
   params/metrics/model to **MLflow**, persists `model.pkl`.
4. **Prediction Pipeline** — reconstructs the same feature vector for a single
   movie input and returns a win probability.
5. **FastAPI** — serves `/health` and `/predict` on top of the prediction pipeline.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

```bash
python main.py
```

This populates `artifacts/` with the merged dataset, transformed data, feature list,
trained model, metrics, and an `mlruns/` MLflow tracking store.

## View MLflow Experiments

```bash
mlflow ui --backend-store-uri artifacts/mlruns
```

Open `http://localhost:5000` to inspect runs, params, metrics, and logged models.

## Run the FastAPI Service

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

- Interactive docs: `http://localhost:8000/docs`
- Health check: `GET /health`
- Prediction: `POST /predict`

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "imdb_score": 8.4,
        "budget": 150000000,
        "duration": 148,
        "title_year": 2023,
        "genre": "Drama",
        "country": "USA"
      }'
```

**Example response:**

```json
{
  "prediction": 0,
  "winner_probability": 42.48,
  "message": "This movie is not predicted to win an Oscar."
}
```

## Optional: Streamlit UI

```bash
streamlit run app_streamlit.py
```

## Docker

The image trains the model at build time, so it's immediately servable on run.

```bash
docker build -t oscar-predictor .
docker run -p 8000:8000 oscar-predictor
```

Then visit `http://localhost:8000/docs`.

## Tech Stack

Python · Pandas · Scikit-learn · MLflow · FastAPI · Uvicorn · Pydantic · Docker · Streamlit

## Notes

- The original prototype (`app.py` in the source repo) retrained a simplified
  heuristic model on every UI interaction using IMDb data alone. This system
  instead trains once, offline, on the true merged IMDb + Oscar dataset, tracks
  the run in MLflow, and serves the persisted model via API — the standard
  production pattern.
