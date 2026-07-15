"""Trains the RandomForest classifier and logs the run to MLflow."""
import sys
import os
import json

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    
)
from src.oscar_predictor.entity.config_entity import ModelTrainerConfig, MLflowConfig
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException
from src.oscar_predictor.utils.common import save_object

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig, mlflow_config: MLflowConfig):
        self.config = config
        self.mlflow_config = mlflow_config

    def initiate_model_training(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Train RandomForestClassifier, log to MLflow, and persist the model artifact."""
        try:
            logger.info("Starting model training")

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=y,
            )

            mlflow.set_tracking_uri(f"file:{self.mlflow_config.tracking_uri}")
            mlflow.set_experiment(self.mlflow_config.experiment_name)

            with mlflow.start_run():
                param_dist = {
                    "n_estimators": [100, 200, 300, 500],
                    "max_depth": [None, 10, 20, 30, 40],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                    "max_features": ["sqrt", "log2"],
                    "bootstrap": [True, False],
                }
                model = RandomForestClassifier(
                    random_state=self.config.random_state,
                    class_weight="balanced",
                )
                
                random_search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=param_dist,
                    n_iter=50,
                    scoring="f1",
                    cv=5,
                    verbose=1,
                    random_state=self.config.random_state,
                    n_jobs=-1,
                )
                random_search.fit(X_train, y_train)
                model = random_search.best_estimator_

                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]
                metrics = {
                    "accuracy": accuracy_score(y_test, y_pred),
                    "precision": precision_score(y_test, y_pred, zero_division=0),
                    "recall": recall_score(y_test, y_pred, zero_division=0),
                    "f1_score": f1_score(y_test, y_pred, zero_division=0),
                    "roc_auc":roc_auc_score(y_test,y_prob),
                    "pr_auc":average_precision_score(y_test,y_prob)
                }
                logger.info(f"Model metrics: {metrics}")
                os.makedirs("artifacts/model_trainer", exist_ok=True)

                cm = confusion_matrix(y_test, y_pred)

                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=["No Oscar", "Oscar"]
                )

                disp.plot(cmap="Blues")

                plt.tight_layout()

                cm_path = "artifacts/model_trainer/confusion_matrix.png"

                plt.savefig(cm_path)

                plt.close()

                mlflow.log_artifact(cm_path)
                
                RocCurveDisplay.from_predictions(
                    y_test,
                    y_prob
                )

                plt.tight_layout()

                roc_path = "artifacts/model_trainer/roc_curve.png"

                plt.savefig(roc_path)

                plt.close()

                mlflow.log_artifact(roc_path)
                
                PrecisionRecallDisplay.from_predictions(
                    y_test,
                    y_prob
                )

                plt.tight_layout()

                pr_path = "artifacts/model_trainer/pr_curve.png"

                plt.savefig(pr_path)

                plt.close()

                mlflow.log_artifact(pr_path)
                importance = pd.DataFrame({
                    "feature": X.columns,
                    "importance": model.feature_importances_
                })

                importance = importance.sort_values(
                    by="importance",
                    ascending=False
                )

                os.makedirs("artifacts/model_trainer", exist_ok=True)

                importance.to_csv(
                    "artifacts/model_trainer/feature_importance.csv",
                    index=False
                )

                logger.info(
                    "\nTop 20 Feature Importances:\n%s",
                    importance.head(20).to_string(index=False)
                )

                mlflow.log_artifact(
                    "artifacts/model_trainer/feature_importance.csv"
                )
                mlflow.log_artifact(
                    "artifacts/model_trainer/feature_importance.csv"
                )
                mlflow.log_params(random_search.best_params_)
                mlflow.log_metric(
                    "best_cv_f1",
                    random_search.best_score_,
                )
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(model, artifact_path="model")

            save_object(self.config.model_path, model)
            os.makedirs(os.path.dirname(self.config.metrics_path), exist_ok=True)
            with open(self.config.metrics_path, "w") as f:
                json.dump(metrics, f, indent=4)

            logger.info(f"Model saved to: {self.config.model_path}")
            return metrics
        except Exception as e:
            raise CustomException(e, sys)
