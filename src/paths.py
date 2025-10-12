# Paths
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

RAW_DATA_DIR = PROJECT_ROOT / "data/raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data/processed"
LOGS_DIR = PROJECT_ROOT / "experiments/logs"
OUTPUTS_DIR = PROJECT_ROOT / "experiments/outputs"
CONFIGS_DIR = PROJECT_ROOT / "experiments/configs"