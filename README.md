# 🏆 Oscar AI Predictor — Production ML Classification System

A production-oriented Machine Learning system that predicts the probability of a movie winning an **Academy Award (Oscar)** using IMDb metadata combined with historical Oscar award records.

This project demonstrates an end-to-end ML engineering workflow covering:

- Data ingestion and integration
- Feature engineering
- Model training
- Model evaluation
- Experiment tracking with MLflow
- Model serialization
- FastAPI inference deployment
- Docker containerization
- Streamlit interactive application

The system follows a modular architecture where data processing, training, and inference pipelines are separated to maintain reproducibility and scalability.

---

# 🎯 Project Objective

The objective is to build a machine learning classification system that estimates whether a movie is likely to win an Oscar based on historical patterns.

The model analyzes movie characteristics such as:

- IMDb rating
- Runtime
- Release year
- Budget
- Revenue
- ROI
- Review statistics
- Genre
- Language
- Country
- Content rating

The output provides:

- Oscar winner classification
- Probability score for winning

---

# 🏗️ System Architecture

```
                IMDb Metadata
                     +
           Academy Award Dataset

                     │

                     ▼

              Data Ingestion

                     │

                     ▼

          Data Transformation

        ├── Data Cleaning
        ├── Missing Value Handling
        ├── Feature Engineering
        ├── Numerical Transformation
        └── Categorical Encoding

                     │

                     ▼

             Model Training

        ├── Random Forest Classifier
        ├── Model Evaluation
        └── MLflow Tracking

                     │

                     ▼

             Saved Model Artifact

                     │

                     ▼

          Prediction Pipeline

              │              │

              ▼              ▼

          FastAPI API    Streamlit UI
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
│   └── raw datasets
│
├── artifacts/
│   ├── transformed_data
│   ├── trained_model
│   ├── feature_list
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
- Historical Academy Award records

The datasets are merged using movie identifiers such as:

- Movie title
- Release year

The merged dataset becomes the foundation for training.

---

# 🧠 Feature Engineering

The transformation pipeline converts raw movie information into a model-ready feature matrix.

## Selected Numerical Features

The model uses:

| Feature | Description |
|-|-|
| imdb_score | IMDb rating |
| duration | Movie runtime |
| title_year | Release year |
| budget | Production budget |
| gross | Revenue generated |
| roi | Return on investment |
| log_gross | Log transformed revenue |
| log_votes | Log transformed vote count |
| critic_user_ratio | Critic to user review ratio |
| num_critic_for_reviews | Number of critic reviews |
| num_user_for_reviews | Number of user reviews |
| budget_level | Budget category |
| log_budget | Log transformed budget |


---

## Categorical Feature Engineering

Categorical variables are converted using one-hot encoding.

### Genre Encoding

The first genre is extracted from the original genre list:

```
main_genre
```

Example:

```
Drama|Romance|History

↓

Drama
```

Generated features:

```
genre_Drama
genre_Action
genre_Comedy
...
```

---

## Language Encoding

The top five most frequent languages are retained.

Remaining languages are grouped:

```
Other
```

Generated features:

```
language_English
language_French
language_Other
...
```

---

## Country Encoding

The most frequent countries are preserved using configurable top-N selection.

Remaining countries:

```
Other
```

Generated features:

```
country_USA
country_UK
country_Other
...
```

---

## Content Rating Encoding

Movie ratings are converted into numerical indicators.

Examples:

```
rating_PG
rating_PG-13
rating_R
```

---

# 🔄 Feature Transformation Flow

```
Raw Dataset

     │

     ▼

Column Selection

     │

     ▼

Missing Value Removal

     │

     ▼

Numerical Engineering

     ├── log_budget
     ├── log_gross
     └── log_votes

     │

     ▼

Categorical Encoding

     ├── Genre Encoding
     ├── Language Encoding
     ├── Country Encoding
     └── Rating Encoding

     │

     ▼

Final Feature Matrix

     │

     ▼

Random Forest Classifier
```

---

# 🎯 Target Variable

The model predicts whether a movie won an Oscar.

Target transformation:

```
False → 0

True → 1
```

The final dataset contains:

```
X → Engineered Features

y → Oscar Winner Label
```

---

# 🤖 Model Training

The system uses:

```
Random Forest Classifier
```

Training characteristics:

- Class-balanced learning
- Feature consistency between training and inference
- Model serialization
- MLflow experiment tracking

Saved model:

```
model.pkl
```

---

# 📊 Model Performance

The model is evaluated using classification metrics.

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
| Precision | Correctness of predicted Oscar winners |
| Recall | Ability to identify actual Oscar winners |
| F1 Score | Balance between precision and recall |
| ROC-AUC | Ranking capability between classes |
| PR-AUC | Evaluation under class imbalance |

Because Oscar-winning movies represent a minority class, recall, F1-score, ROC-AUC, and PR-AUC provide better insight than accuracy alone.

---

# 🔬 MLflow Experiment Tracking

The project integrates MLflow for experiment management.

Tracked information:

## Parameters

- Model configuration
- Hyperparameters
- Training settings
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

Stored artifacts:

- Trained model
- Feature list
- Metrics
- MLflow experiment runs

Run:

```bash
mlflow ui --backend-store-uri artifacts/mlruns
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

The pipeline performs:

- Dataset ingestion
- Feature transformation
- Model training
- Evaluation
- MLflow logging
- Artifact generation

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

Endpoint:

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

- Interactive movie input
- Real-time prediction
- Probability visualization
- Uses trained production model

---

# 🐳 Docker Deployment

Build:

```bash
docker build -t oscar-predictor .
```

Run:

```bash
docker run -p 8000:8000 oscar-predictor
```

Provides:

- Reproducible environment
- Packaged ML model
- Production inference API

---

# 🛠️ Tech Stack

## Programming

- Python


## Data Science

- Pandas
- NumPy
- Jupyter Notebook


## Machine Learning

- Scikit-learn
- Random Forest Classifier
- Feature Engineering
- Classification
- Model Evaluation


## MLOps

- MLflow
- Experiment Tracking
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

---

# 🧠 Engineering Practices Demonstrated

✅ Modular ML architecture  
✅ Separation of training and inference  
✅ Configuration-driven pipeline  
✅ Centralized logging  
✅ Custom exception handling  
✅ Experiment tracking  
✅ Feature consistency management  
✅ API-based inference  
✅ Containerized deployment  
✅ Reproducible ML workflow  

---

# 📌 Future Improvements

- Hyperparameter optimization
- MLflow model registry
- CI/CD automation
- Cloud deployment
- Model monitoring
- Explainable AI with SHAP
- Automated retraining pipeline

---

# 👨‍💻 Author

**Shahvez Memon**

GitHub:
https://github.com/ShahvezAli784

LinkedIn:
https://linkedin.com/in/shahvez-memon-528a18405
