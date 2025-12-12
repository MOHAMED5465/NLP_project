"""
Model training module for Spam detection ML Pipeline.

This module handles model training, comparison and evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

import mlflow
# TODO Import additional models (Workshop 3)

# TODO Import MLflow (Workshop 4)

from utils.config import MODEL_TYPES, RANDOM_STATE, TARGET_COL, MESSAGE_COL, NB_ITERATIONS
from .evaluator import Evaluator
from utils.logger import get_logger

class ModelTrainer:
    """
    Model trainer for spam detection prediction.
    
    Handles training of different classifaction models, model comparison,
    and model persistence.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.trained_models = {}
        self.evaluator = Evaluator()
        self.best_model = None
        self.best_model_name = None
    

    def create_model(self, model_type, max_iter=NB_ITERATIONS, **params):
        """
        Create a model instance of the specified type.
        
        Args:
            model_type: Type of model ('linear', ...)
            **params: Model-specific parameters
            
        Returns:
            Initialized model instance
        """
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")
        
        # Create model instance based on model_type
        else:
            if model_type == 'logistic_regression':
                model = LogisticRegression(max_iter=max_iter, **params)
        return model
    
    def train_single_model(self, X, y, model_type='logistic_regression', max_iter=NB_ITERATIONS, **model_params):
        """
        Train a single model.
        
        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of model to train
            **model_params: Model-specific parameters
            
        Returns:
            Trained model instance
        """
        logger = get_logger()
        logger.substep(f"Training {model_type.title()} Model")

        # TODO Add MLflow parameter logging (Workshop 4)
        if mlflow.active_run():
            pass
        # TODO Train the model
        model = self.create_model(model_type=model_type, max_iter=max_iter, **model_params)
        model.fit(X, y)
        # TODO Store trained model
        self.trained_models[model_type] = model
        # TODO Calculate training score
        y_pred = model.predict(X)
        train_score=self.evaluator.calculate_metrics(y,y_pred)

        # Logging
        with logger.indent():
            logger.model_info(f"Training accuracy score: {train_score['accuracy']:.4f}")
            logger.model_info(f"Training precision score: {train_score['precision']:.4f}")
            logger.model_info(f"Training recall score: {train_score['recall']:.4f}")
        
        logger.success(f"{model_type.title()} model training completed")

        return model
    
    
    def predict(self, model, X):
        """
        Make predictions using a trained model.
        
        Args:
            model: Trained model
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        logger = get_logger()
        
        # TODO Make predictions using model
        predictions = model.predict(X)
        # Logging
        logger.success(f"Generated {len(predictions)} predictions")
        
        return predictions