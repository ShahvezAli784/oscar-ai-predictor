"""Feature engineering: log-budget, genre/country one-hot encoding, target prep."""
import sys
import os
from typing import Tuple

import numpy as np
import pandas as pd

from src.oscar_predictor.entity.config_entity import DataTransformationConfig
from src.oscar_predictor.config.constants import TARGET_COLUMN
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException
from src.oscar_predictor.utils.common import save_object

logger = get_logger(__name__)


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def initiate_data_transformation(self, merged_data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Transform merged raw data into a model-ready feature matrix (X) and target (y)."""
        try:
            logger.info("Starting data transformation")
            merged_data = pd.read_csv(merged_data_path)

            merged_data["main_genre"] = merged_data["genres"].str.split("|").str[0]

            ml_data = merged_data[
                [
                  TARGET_COLUMN,
                "imdb_score",
                "duration",
                "title_year",
                "budget",
                "gross",
                "roi",
                "log_gross",
                "log_votes",
                "critic_user_ratio",
                "num_critic_for_reviews",
                "num_user_for_reviews",
                "budget_level",
                "main_genre",
                "country",
                "language",
                "content_rating",
                ]
            ].dropna()
            ml_data["log_budget"] = np.log1p(ml_data["budget"])
            ml_data.drop(columns=["budget"], inplace=True)
            ml_data[TARGET_COLUMN] = ml_data[TARGET_COLUMN].astype(bool).astype(int)

            top_languages = (
                ml_data["language"]
                .value_counts()
                .head(5)
                .index
                )
            ml_data["language_clean"] = ml_data["language"].apply(
             lambda x: x if x in top_languages else "Other"
            )
            language_dummies = pd.get_dummies(
                ml_data["language_clean"],
                prefix="language"
            )
            ml_data = pd.concat([ml_data, language_dummies], axis=1)
            
            genre_dummies = pd.get_dummies(ml_data["main_genre"], prefix="genre")
            ml_data = pd.concat([ml_data, genre_dummies], axis=1)

            top_countries = ml_data["country"].value_counts().head(
                self.config.top_n_countries
            ).index
            ml_data["country_clean"] = ml_data["country"].apply(
                lambda x: x if x in top_countries else "Other"
            )
            
            rating_dummies = pd.get_dummies(
                ml_data["content_rating"],
                prefix="rating"
            )

            ml_data = pd.concat([ml_data, rating_dummies], axis=1)
            country_dummies = pd.get_dummies(ml_data["country_clean"], prefix="country")
            ml_data = pd.concat([ml_data, country_dummies], axis=1)

            ml_data = ml_data.drop(
                columns=["main_genre", "country", "country_clean", "language","language_clean","content_rating"]
            )

            X = ml_data.drop(columns=[TARGET_COLUMN])
            
            y = ml_data[TARGET_COLUMN]
            logger.info(f"Feature matrix shape: {X.shape}, target shape: {y.shape}")

            os.makedirs(os.path.dirname(self.config.transformed_data_path), exist_ok=True)
            transformed = pd.concat([X, y], axis=1)
            transformed.to_csv(self.config.transformed_data_path, index=False)

            save_object(self.config.feature_list_path, X.columns.tolist())
            logger.info(f"Feature list saved to: {self.config.feature_list_path}")

            return X, y
        except Exception as e:
            raise CustomException(e, sys)
