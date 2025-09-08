"""
Central configuration for dataset paths and training defaults.
Edit these paths as needed for your environment.
"""

from pathlib import Path

# Root data directory. Inside it we expect folders per class (class-per-folder structure).
DATA_ROOT = Path("data/plantvillage_selected")

# Prepared dataset split directories (created by data_prep.py)
PREPARED_ROOT = Path("data/prepared")  # will contain 'train', 'val', 'test' subfolders

# Model artifacts
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "plant_disease_cnn.keras"
LABELS_JSON = ARTIFACTS_DIR / "labels.json"
NORMALIZATION_JSON = ARTIFACTS_DIR / "normalization.json"

# Default image settings
IMG_SIZE = (224, 224)  # H, W
COLOR_MODE = "rgb"     # use "grayscale" if you want 1-channel
CHANNELS = 3

# Default split ratios
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Random seed for reproducibility
SEED = 42
