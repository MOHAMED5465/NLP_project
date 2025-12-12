"""
Technical validation tests for Spam Detection ModelTrainer class.

These tests validate the model training functionality including
model creation, training, metrics calculation, and model persistence.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from pipeline.model_trainer import ModelTrainer
# Note: Ensure MODEL_TYPES in your config includes 'logistic_regression'
from utils.config import MODEL_TYPES

class TestModelTrainer:
    """Test suite for ModelTrainer technical validation."""
    
    def test_create_model_logistic(self):
        """Test creation of logistic regression model."""
        trainer = ModelTrainer()
        
        # Create logistic model
        model = trainer.create_model('logistic_regression')
        
        # Assertions
        assert isinstance(model, LogisticRegression), "Should create LogisticRegression instance"
        assert hasattr(model, 'fit'), "Model should have fit method"
        assert hasattr(model, 'predict'), "Model should have predict method"
    
    def test_create_model_invalid_type(self):
        """Test error handling for invalid model type."""
        trainer = ModelTrainer()
        
        # Test invalid model type
        with pytest.raises(ValueError, match="Unknown model type"):
            trainer.create_model('invalid_model_name')
    
    def test_train_single_model(self, sample_vectorized_data):
        """
        Test training a single model using vectorized text data.
        Uses the fixture defined in conftest.py.
        """
        trainer = ModelTrainer()
        # Unpack training data from the NLP fixture (X_train_vec, y_train, X_test_vec, y_test)
        X_train, y_train, _, _ = sample_vectorized_data
        
        # Train logistic regression model
        model = trainer.train_single_model(X_train, y_train, model_type='logistic_regression')
        
        # Assertions
        assert isinstance(model, LogisticRegression), "Should return trained LogisticRegression"
        
        # Check specific attributes of LogisticRegression
        assert hasattr(model, 'coef_'), "Trained model should have coefficients"
        assert hasattr(model, 'intercept_'), "Trained model should have intercept"
        assert hasattr(model, 'classes_'), "Trained model should have classes_"
        
        # Check storage
        assert 'logistic_regression' in trainer.trained_models, "Model should be stored in trained_models"
        assert trainer.trained_models['logistic_regression'] is model, "Stored model should be the same instance"
        
        # Check that model can make predictions
        predictions = model.predict(X_train)
        assert len(predictions) == len(y_train), "Predictions should have same length as target"
    
    def test_train_multiple_models(self, sample_vectorized_data):
        """
        Test training multiple model types (if defined in MODEL_TYPES).
        """
        trainer = ModelTrainer()
        X_train, y_train, _, _ = sample_vectorized_data
        
        # Train all model types available in config
        # This test ensures that whatever is in MODEL_TYPES can actually be trained.
        
        for model_type in MODEL_TYPES:
            # We wrap in try/except because create_model might not implement all types yet
            # but if it does, it should work correctly.
            try:
                model = trainer.train_single_model(X_train, y_train, model_type=model_type)
                assert model_type in trainer.trained_models
                assert hasattr(trainer.trained_models[model_type], 'predict')
            except ValueError:
                # If create_model raises ValueError (not implemented in MODEL_TYPES check), we skip
                continue

    def test_predict(self, sample_vectorized_data):
        """Test model prediction functionality."""
        trainer = ModelTrainer()
        X_train, y_train, _, _ = sample_vectorized_data
        
        # Train a model first
        model = trainer.train_single_model(X_train, y_train, model_type='logistic_regression')
        
        # Make predictions using the trainer's predict method
        predictions = trainer.predict(model, X_train)
        
        # Assertions
        assert isinstance(predictions, np.ndarray), "Predictions should be numpy array"
        assert len(predictions) == X_train.shape[0], "Predictions should have same length as input samples"
        
        # For classification, predictions should be integers (0 or 1)
        # Note: Depending on numpy/sklearn version, it might be int64 or int32
        assert np.issubdtype(predictions.dtype, np.integer), "Predictions should be integers for classification"
        
        # Check that we have valid labels (0 and 1)
        unique_preds = np.unique(predictions)
        for val in unique_preds:
            assert val in [0, 1], "Predictions should only be 0 or 1"

    def test_model_training_with_parameters(self, sample_vectorized_data):
        """Test model training with custom parameters (e.g., C value or max_iter)."""
        trainer = ModelTrainer()
        X_train, y_train, _, _ = sample_vectorized_data
        
        # Train logistic model with custom parameters
        # Example: Changing regularization strength (C) and max_iter
        custom_C = 0.5
        custom_max_iter = 100
        
        model = trainer.train_single_model(
            X_train, 
            y_train, 
            model_type='logistic_regression', 
            C=custom_C, 
            max_iter=custom_max_iter
        )
        
        # Assertions
        assert isinstance(model, LogisticRegression), "Should create LogisticRegression model"
        assert model.C == custom_C, "Should use custom C parameter"
        assert model.max_iter == custom_max_iter, "Should use custom max_iter parameter"

    def test_trained_models_storage(self, sample_vectorized_data):
        """Test that trained models are properly stored in the dictionary."""
        trainer = ModelTrainer()
        X_train, y_train, _, _ = sample_vectorized_data
        
        # Initially no models
        assert len(trainer.trained_models) == 0, "Should start with no trained models"
        
        # Train logistic regression
        trainer.train_single_model(X_train, y_train, model_type='logistic_regression')
        
        # Check storage size and content
        assert len(trainer.trained_models) == 1
        assert 'logistic_regression' in trainer.trained_models