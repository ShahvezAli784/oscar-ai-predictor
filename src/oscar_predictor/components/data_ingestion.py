"""Loads raw CSVs and merges IMDb metadata with Oscar award records."""
import sys
import os

import pandas as pd
import numpy as np

from src.oscar_predictor.entity.config_entity import DataIngestionConfig
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def initiate_data_ingestion(self) -> str:
        """Merge oscar award data with IMDb metadata on (title, year). Returns merged CSV path."""
        try:
            logger.info("Starting data ingestion")

            oscars = pd.read_csv(self.config.oscar_award_path)
            imdb = pd.read_csv(self.config.movie_metadata_path)
            logger.info(f"Oscar dataset shape: {oscars.shape}, IMDb dataset shape: {imdb.shape}")

            oscars["film"] = (oscars["film"]
                                .str.strip()
                                .str.lower()
                                .str.replace(r"\s+"," ",regex=True)
            )
            imdb["movie_title"] = (
                imdb["movie_title"]
                .str.strip()
                .str.lower()
                .str.replace(r"\s+", " ", regex=True)
            )
            imdb = imdb.dropna(subset=["budget","gross", "duration", "title_year"])
            oscars = oscars.dropna(subset=["film"])
            
            imdb = imdb[
                        [
                            "movie_title",
                            "title_year",
                            "budget",
                            "gross",
                            "duration",
                            "genres",
                            "country",
                            "language",
                            "content_rating",
                            "imdb_score",
                            "num_voted_users",
                            "num_critic_for_reviews",
                            "num_user_for_reviews",
                        ]
                    ]
            
            oscars = oscars[
                [
                    "film",
                    "year_film",
                    "winner",
                    "canon_category",
                ]
             ]
            
            imdb = imdb.drop_duplicates(subset=["movie_title","title_year"])
            oscars =oscars.drop_duplicates(subset=["film","year_film","canon_category"])
            merged_data = pd.merge(
                oscars,
                imdb,
                left_on=["film", "year_film"],
                right_on=["movie_title", "title_year"],
                how="left",
                validate="m:1",
            )
            
            before = len(merged_data)

            merged_data = merged_data.dropna(subset=["budget", "duration", "imdb_score"])
            logger.info(
                f"Dropped {before - len(merged_data)} rows after merge due to missing values."
            )           
            logger.info(f"Merged dataset shape: {merged_data.shape}")
            matched = merged_data["movie_title"].notna().sum()

            logger.info(
                f"Matched IMDb records: {matched}/{len(oscars)}"
            )
            
            merged_data["roi"] = (
                merged_data["gross"] /
                merged_data["budget"].clip(lower=1)
            )
            merged_data["log_gross"] = np.log1p(merged_data["gross"])
            merged_data["movie_age"] = 2025 - merged_data["title_year"]
            merged_data["log_budget"] = np.log1p(merged_data["budget"])
            merged_data["critic_user_ratio"] = (
                np.log1p(merged_data["num_critic_for_reviews"]) /
                np.log1p(merged_data["num_user_for_reviews"])
            )
            merged_data["log_votes"] = np.log1p(merged_data["num_voted_users"])
            merged_data["budget_level"] = pd.qcut(
                merged_data["budget"],
                q=4,
                labels=False
            )
            os.makedirs(os.path.dirname(self.config.merged_data_path), exist_ok=True)
            merged_data.to_csv(self.config.merged_data_path, index=False)
            logger.info(f"Merged data saved to: {self.config.merged_data_path}")

            return str(self.config.merged_data_path)
        except Exception as e:
            raise CustomException(e, sys)
