"""Reusable utility functions shared across components."""
import os
import sys
import pickle
from pathlib import Path
from typing import Any, Dict

import yaml

from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException

logger = get_logger(__name__)


def read_yaml(path: Path) -> Dict[str, Any]:
    """Read a YAML file and return its contents as a dict."""
    try:
        with open(path, "r") as f:
            content = yaml.safe_load(f)
        logger.info(f"YAML file loaded successfully from: {path}")
        return content
    except Exception as e:
        raise CustomException(e, sys)


def create_directories(paths: list) -> None:
    """Create a list of directories if they do not already exist."""
    try:
        for path in paths:
            os.makedirs(path, exist_ok=True)
            logger.info(f"Directory ensured: {path}")
    except Exception as e:
        raise CustomException(e, sys)


def save_object(file_path: Path, obj: Any) -> None:
    """Serialize any Python object to disk using pickle."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Object saved at: {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: Path) -> Any:
    """Deserialize a Python object previously saved with save_object."""
    try:
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise CustomException(e, sys)
