"""Static, project-wide constants (paths that never change at runtime)."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]

CONFIG_FILE_PATH = ROOT_DIR / "config" / "config.yaml"
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

TARGET_COLUMN = "winner"
