"""Run this script to execute the end-to-end training pipeline.

Usage:
    python main.py
"""
from src.oscar_predictor.pipeline.training_pipeline import run_training_pipeline
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException
import sys

logger = get_logger(__name__)

if __name__ == "__main__":
    try:
        logger.info(">>>>>> Training pipeline started <<<<<<")
        metrics = run_training_pipeline()
        logger.info(f">>>>>> Training pipeline completed. Metrics: {metrics} <<<<<<")
    except Exception as e:
        raise CustomException(e, sys)
