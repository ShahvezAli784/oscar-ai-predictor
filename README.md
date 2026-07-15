# 🏆 Oscar AI Predictor — Production ML Classification System

A production-ready Machine Learning system that predicts the probability of a movie winning an **Academy Award (Oscar)** using IMDb metadata combined with historical Oscar award records.

The project demonstrates a complete end-to-end ML workflow:

- Data ingestion and dataset integration
- Feature engineering
- Model training and evaluation
- Experiment tracking with MLflow
- Model serialization
- FastAPI inference service
- Docker containerization
- Streamlit interactive interface

Unlike a traditional notebook-based ML project, this system follows a production-oriented architecture where training, inference, and deployment are separated into independent components.

---

# 🚀 Project Overview

The goal of this project is to build a machine learning classifier capable of estimating whether a movie has a high probability of winning an Oscar.

The system combines:

- IMDb movie metadata
- Historical Academy Award records

The final model learns patterns from:

- IMDb rating
- Movie budget
- Runtime
- Release year
- Genre
- Country

and produces:

- Binary prediction
- Oscar winning probability score

---

# 🏗️ System Architecture

```
                 Raw Data Sources

        IMDb Movie Metadata
                +
        Academy Award Records

                    │

                    ▼

          Data Ingestion Pipeline

                    │

                    ▼

          Data Transformation

        ├── Data Cleaning
        ├── Feature Engineering
        ├── Budget Transformation
        ├── Genre Encoding
        └── Country Encoding

                    │

                    ▼

          Model Training Pipeline

        ├── Random Forest Classifier
        ├── Evaluation
        └── MLflow Tracking

                    │

                    ▼

             Saved Model Artifact

                    │

                    ▼

          Prediction Pipeline

                    │

        ┌───────────┴───────────┐

        ▼                       ▼

   FastAPI API            Streamlit UI
```

---

# 📂 Project Structure

```
oscar-ai-predictor/

├── src/oscar_predictor/
│
│   ├── logger.py
│   ├── exception.py
│
│   ├── config/
│   │   ├── constants.py
│   │   └── configuration.py
│
│   ├── entity/
│   │   └── config_entity.py
│
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│
│   └── utils/
│       └── common.py
│
├── config/
│   └── config.yaml
│
├── data/
│   └── source datasets
│
├── artifacts/
│   ├── transformed_data
│   ├── trained_model
│   ├── feature_columns
│   └── mlruns
│
├── notebook/
│   └── notebook.ipynb
│
├── main.py
├── api.py
├── schemas.py
├── app_streamlit.py
├── Dockerfile
├── requirements.txt
└── setup.py
```

---

# ⚙️ Machine Learning Pipeline

## 1. Data Ingestion

The pipeline combines:

- IMDb movie metadata
- Academy Award historical records

The datasets are merged using:

- Movie title
- Release year


---

## 2. Feature Engineering

The transformation pipeline creates model-ready features.

Implemented transformations:

### Numerical Features

- IMDb score
- Budget
- Runtime
- Release year

### Engineered Features

- Log transformed budget:

```
log_budget = log(budget)
```

### Categorical Encoding

- Genre one-hot encoding
- Country encoding
- Unknown categories grouped into `Other`

The pipeline saves the final feature order to ensure training and inference consistency.

---

## 3. Model Training

The system trains:

```
Random Forest Classifier
```

with:

- Class balancing
- MLflow experiment tracking
- Model persistence


The trained model is stored as:

```
model.pkl
```

---

# 📊 Dataset Overview

The dataset combines movie information with Oscar award history.

## Input Features

| Feature | Description |
|-|-|
| IMDb Score | Movie rating |
| Budget | Production budget |
| Duration | Runtime |
| Title Year | Release year |
| Genre | Movie category |
| Country | Production country |

---

# 📈 Model Performance

The model is evaluated using classification metrics tracked through MLflow.

## Evaluation Results

| Metric | Score |
|-|-:|
| Accuracy | 69.49% |
| Precision | 45.36% |
| Recall | 66.17% |
| F1 Score | 53.82% |
| ROC-AUC | 72.56% |
| PR-AUC | 49.01% |

---

## Metric Explanation

| Metric | Purpose |
|-|-|
| Accuracy | Overall prediction correctness |
| Precision | Correct Oscar winner predictions |
| Recall | Ability to detect Oscar winners |
| F1 Score | Balance between precision and recall |
| ROC-AUC | Ranking ability between classes |
| PR-AUC | Performance under class imbalance |

Because Oscar winners represent a minority class, recall, F1-score, ROC-AUC, and PR-AUC provide more meaningful evaluation than accuracy alone.

---

# 🔬 MLflow Experiment Tracking

The project integrates MLflow to track machine learning experiments.

Tracked information:

## Parameters

- Model type
- Hyperparameters
- Training configuration
- Feature configuration


## Metrics

```
accuracy: 0.6949

precision: 0.4536

recall: 0.6616

f1_score: 0.5382

roc_auc: 0.7255

pr_auc: 0.4901
```


## Artifacts

MLflow stores:

- Trained model
- Metrics
- Parameters
- Feature configurations


Run MLflow UI:

```bash
mlflow ui --backend-store-uri artifacts/mlruns
```

Open:

```
http://localhost:5000
```

---

# 🚀 Installation

Clone repository:

```bash
git clone https://github.com/ShahvezAli784/oscar-ai-predictor.git

cd oscar-ai-predictor
```

Create environment:

```bash
python -m venv .venv
```

Activate:

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```


Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🏋️ Train Model

Run:

```bash
python main.py
```

The pipeline will:

- Load datasets
- Perform preprocessing
- Generate features
- Train model
- Evaluate performance
- Save artifacts
- Track experiment with MLflow

---

# 🌐 FastAPI Deployment

Start API:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```


Documentation:

```
http://localhost:8000/docs
```


---

# 🔮 Prediction API

## Endpoint

```
POST /predict
```


Example request:

```json
{
    "imdb_score": 8.4,
    "budget": 150000000,
    "duration": 148,
    "title_year": 2023,
    "genre": "Drama",
    "country": "USA"
}
```


Response:

```json
{
    "prediction": 0,
    "winner_probability": 42.48,
    "message": "This movie is not predicted to win an Oscar."
}
```

---

# 🎨 Streamlit Application

Run:

```bash
streamlit run app_streamlit.py
```

Features:

- Interactive prediction interface
- User-friendly inputs
- Real-time probability estimation
- Uses production-trained model

---

# 🐳 Docker Deployment

Build image:

```bash
docker build -t oscar-predictor .
```


Run container:

```bash
docker run -p 8000:8000 oscar-predictor
```


The container provides:

- Model inference API
- Production environment
- Reproducible deployment

---

# 🛠️ Tech Stack

## Programming

- Python


## Machine Learning

- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Feature Engineering
- Model Evaluation


## MLOps

- MLflow
- Model Tracking
- Model Serialization
- Configuration Management
- Logging
- Exception Handling


## Backend

- FastAPI
- Pydantic
- Uvicorn


## Deployment

- Docker
- Streamlit


## Development

- Git
- GitHub
- Jupyter Notebook

---

# 🧠 Engineering Practices Demonstrated

✅ Modular ML architecture  
✅ Separation of training and inference  
✅ Configuration-driven pipelines  
✅ Centralized logging  
✅ Custom exception handling  
✅ Experiment tracking  
✅ Reproducible workflows  
✅ API-based model serving  
✅ Containerized deployment  

---

# 📌 Future Improvements

- Hyperparameter optimization
- Model registry with MLflow
- CI/CD pipeline
- Cloud deployment
- Model monitoring
- Automated retraining pipeline
- Explainable AI using SHAP

---

# 👨‍💻 Author

**Shahvez Memon**

GitHub:
https://github.com/ShahvezAli784

LinkedIn:
https://linkedin.com/in/shahvez-memon-528a18405
