"""Orchestrates the full training pipeline: ingestion -> transformation -> training."""
import sys

from src.oscar_predictor.config.configuration import ConfigurationManager
from src.oscar_predictor.components.data_ingestion import DataIngestion
from src.oscar_predictor.components.data_transformation import DataTransformation
from src.oscar_predictor.components.model_trainer import ModelTrainer
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException

logger = get_logger(__name__)


def run_training_pipeline() -> dict:
    try:
        config_manager = ConfigurationManager()

        data_ingestion = DataIngestion(config_manager.get_data_ingestion_config())
        merged_data_path = data_ingestion.initiate_data_ingestion()

        data_transformation = DataTransformation(
            config_manager.get_data_transformation_config()
        )
        X, y = data_transformation.initiate_data_transformation(merged_data_path)

        model_trainer = ModelTrainer(
            config_manager.get_model_trainer_config(),
            config_manager.get_mlflow_config(),
        )
        metrics = model_trainer.initiate_model_training(X, y)

        logger.info("Training pipeline completed successfully")
        return metrics
    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    run_training_pipeline()
