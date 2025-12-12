"""
Configuration for Air Quality ML Pipeline.

This module contains all configuration constants used throughout
the pipeline. Students don't need to modify this file.
"""

from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================

# Base project directory (automatically detected)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# File names
DATA_EMAIL  = "email_spam.csv"
DATA_SMS = "sms_email.csv"

# Column names
MESSAGE_COL = "message"
TARGET_COL = "label"
# Test size
TRAIN_TEST_SPLIT_SIZE = 0.2
# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================
TOKEN_REGEX = "([A-Za-z0-9][A-Za-z0-9]+)"
# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================
# Number of features
NB_FEATURES = 5000

# Number of features to select
N_FEATURES_SELECTKBEST = 15
N_FEATURES_RFE = 15

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
# Number of iterations
NB_ITERATIONS = 5000

# TODO Add XGBoost and LightGBM support (Workshop 3)
# Available model types
MODEL_TYPES = ["logistic_regression"]


# Random state for reproducibility
RANDOM_STATE = 3


# =============================================================================
# MLFLOW CONFIGURATION
# =============================================================================

# TODO Add MLflow tracking configuration (Workshop 4)
MLFLOW_EXPERIMENT_NAME = "nlp_ml"
MLFLOW_TRACKING_URI = "./mlruns"
# TODO_END

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================


# Metrics to calculate
METRICS = ["acc", "prec", "rec", "f1"]

def get_data_file_path(filename):
    """Get full path to a data file."""
    return DATA_PATH / filename
