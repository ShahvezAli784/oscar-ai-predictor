"""Reads config.yaml and produces strongly-typed configuration entities."""
import sys

from src.oscar_predictor.config.constants import CONFIG_FILE_PATH, ROOT_DIR
from src.oscar_predictor.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    MLflowConfig,
)
from src.oscar_predictor.utils.common import read_yaml
from src.oscar_predictor.exception import CustomException
from src.oscar_predictor.logger import get_logger

logger = get_logger(__name__)


class ConfigurationManager:
    """Single source of truth for all component configurations."""

    def __init__(self, config_file_path=CONFIG_FILE_PATH):
        try:
            self.config = read_yaml(config_file_path)
        except Exception as e:
            raise CustomException(e, sys)

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        cfg = self.config["data_ingestion"]
        return DataIngestionConfig(
            movie_metadata_path=ROOT_DIR / cfg["movie_metadata_path"],
            oscar_award_path=ROOT_DIR / cfg["oscar_award_path"],
            merged_data_path=ROOT_DIR / cfg["merged_data_path"],
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        cfg = self.config["data_transformation"]
        return DataTransformationConfig(
            transformed_data_path=ROOT_DIR / cfg["transformed_data_path"],
            feature_list_path=ROOT_DIR / cfg["feature_list_path"],
            top_n_countries=cfg["top_n_countries"],
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = self.config["model_trainer"]
        return ModelTrainerConfig(
            model_path=ROOT_DIR / cfg["model_path"],
            metrics_path=ROOT_DIR / cfg["metrics_path"],
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            n_estimators=cfg["n_estimators"],
        )

    def get_mlflow_config(self) -> MLflowConfig:
        cfg = self.config["mlflow"]
        return MLflowConfig(
            tracking_uri=str(ROOT_DIR / cfg["tracking_uri"]),
            experiment_name=cfg["experiment_name"],
        )
