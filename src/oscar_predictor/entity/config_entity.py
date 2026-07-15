"""Typed configuration objects passed to each pipeline component."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    movie_metadata_path: Path
    oscar_award_path: Path
    merged_data_path: Path


@dataclass(frozen=True)
class DataTransformationConfig:
    transformed_data_path: Path
    feature_list_path: Path
    top_n_countries: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    model_path: Path
    metrics_path: Path
    test_size: float
    random_state: int
    n_estimators: int


@dataclass(frozen=True)
class MLflowConfig:
    tracking_uri: str
    experiment_name: str
