"""
Shared fixtures for Spam Detection test modules.

This module contains common fixtures used across multiple test files
to ensure consistency and reduce code duplication.
"""

import pandas as pd
import numpy as np
import pytest
import re
from sklearn.feature_extraction.text import CountVectorizer

# Constants mimicking the notebook configuration
TOKEN_REGEX = "([A-Za-z0-9][A-Za-z0-9]+)"
NB_FEATURES = 10  # Reduced for testing purposes

def _mock_preprocess(message):
    """
    Helper function to mimic FeatureEngineer.preprocess_text 
    without importing the whole pipeline.
    """
    if not isinstance(message, str):
        return str(message)
    
    message = message.lower()
    # Simplified replacements for testing
    message = re.sub(r'\d+', ' tagnumber ', message)
    message = re.sub(r'https?://\S+', ' tagurl ', message)
    message = re.sub(r'\$', ' tagmoney ', message)
    return message

@pytest.fixture
def base_sample_data():
    """
    Create base sample data mimicking the SMS/Email datasets.
    Contains raw messages and labels (0=Ham, 1=Spam).
    """
    data = [
        # Ham messages (Label 0)
        {"message": "Hello friend, how are you?", "label": 0},
        {"message": "Meeting at 10am tomorrow.", "label": 0},
        {"message": "Can you buy some milk?", "label": 0},
        {"message": "See you later alligator.", "label": 0},
        {"message": "The project is due on Friday.", "label": 0},
        
        # Spam messages (Label 1)
        {"message": "WINNER! You won a $1000 prize! Call now.", "label": 1},
        {"message": "FREE entry to a contest. Text WIN to 12345.", "label": 1},
        {"message": "Urgent! Your account is compromised.", "label": 1},
        {"message": "Buy cheap watches at www.fake-site.com", "label": 1},
        {"message": "Congratulations, you've been selected.", "label": 1}
    ]
    
    df = pd.DataFrame(data)
    
    # Introduce a duplicate to test cleaning functions
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    
    return df


@pytest.fixture
def sample_train_test_split(base_sample_data):
    """
    Create a train/test split from the base data.
    Returns the 4 standard variables used in the notebook.
    """
    # Remove duplicates first (simulating the notebook step)
    df = base_sample_data.drop_duplicates()
    
    # Simple manual split for reproducibility in tests
    # Ensure we have enough data for both train and test
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df['message']
    y_train = train_df['label']
    X_test = test_df['message']
    y_test = test_df['label']
    
    return X_train, X_test, y_train, y_test


@pytest.fixture
def sample_vectorizer():
    """
    Create a CountVectorizer instance configured as in the notebook.
    Includes the preprocessor to generate tags like 'tagnumber'.
    """
    return CountVectorizer(
        token_pattern=TOKEN_REGEX,
        max_features=NB_FEATURES,
        lowercase=True,
        stop_words="english",
        preprocessor=_mock_preprocess  # Use the helper defined above
    )


@pytest.fixture
def sample_vectorized_data(sample_train_test_split, sample_vectorizer):
    """
    Create vectorized feature matrices (X) and target arrays (y).
    Useful for testing model training and evaluation.
    """
    X_train_raw, X_test_raw, y_train, y_test = sample_train_test_split
    
    # Fit on train, transform on both
    vectorizer = sample_vectorizer
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)
    
    return X_train_vec, y_train, X_test_vec, y_test


@pytest.fixture
def sample_classification_predictions():
    """
    Create sample predictions for classification metrics testing.
    Includes True Positives, True Negatives, False Positives, and False Negatives.
    """
    # 0 = Ham, 1 = Spam
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # Predictions with some errors
    y_pred = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    
    # Breakdown:
    # TN: 3 (Indices 0, 1, 3)
    # FP: 1 (Index 2)
    # FN: 1 (Index 5)
    # TP: 3 (Indices 4, 6, 7)
    
    return y_true, y_pred


@pytest.fixture
def temp_model_path(tmp_path):
    """Create temporary path for model saving/loading tests."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir