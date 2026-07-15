"""Loads the trained model/feature-list and transforms raw input into predictions."""
import sys

import numpy as np
import pandas as pd

from src.oscar_predictor.config.configuration import ConfigurationManager
from src.oscar_predictor.utils.common import load_object
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException

logger = get_logger(__name__)


class PredictionInput:
    def __init__(
        self,
        imdb_score: float,
        budget: float,
        duration: int,
        title_year: int,
        genre: str,
        country: str,
    ):
        self.imdb_score = imdb_score
        self.budget = budget
        self.duration = duration
        self.title_year = title_year
        self.genre = genre
        self.country = country

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "imdb_score": self.imdb_score,
                    "duration": self.duration,
                    "title_year": self.title_year,
                    "log_budget": np.log1p(self.budget),
                    f"genre_{self.genre}": 1,
                    f"country_{self.country}": 1,
                }
            ]
        )


class PredictionPipeline:
    """Loads model artifacts once and reuses them for repeated inference calls."""

    def __init__(self):
        try:
            config_manager = ConfigurationManager()
            model_config = config_manager.get_model_trainer_config()
            transformation_config = config_manager.get_data_transformation_config()

            self.model = load_object(model_config.model_path)
            self.feature_list = load_object(transformation_config.feature_list_path)
            logger.info("Prediction pipeline initialized: model and feature list loaded")
        except Exception as e:
            raise CustomException(e, sys)

    def predict(self, input_data: PredictionInput) -> dict:
        try:
            input_df = input_data.to_dataframe()
            input_df = input_df.reindex(columns=self.feature_list, fill_value=0)

            probability = float(self.model.predict_proba(input_df)[0][1])
            prediction = int(self.model.predict(input_df)[0])

            return {
                "prediction": prediction,
                "winner_probability": round(probability * 100, 2),
            }
        except Exception as e:
            raise CustomException(e, sys)
