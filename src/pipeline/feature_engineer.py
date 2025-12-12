"""
Feature engineering module for Spam Detection ML Pipeline.

This module handles text preprocessing and vectorization.
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import CountVectorizer
import mlflow

from utils.config import (
    TOKEN_REGEX, NB_FEATURES
)
from utils.logger import get_logger, LogLevel

class FeatureEngineer:
    """
    Feature engineer for Spam Detection.
    
    Handles text preprocessing and converting text data into 
    numerical vectors using CountVectorizer strategy.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.vectorizer = None
        self.vocabulary = None
    
    @staticmethod
    def preprocess_text(message):
        """
        Preprocesses raw text by normalizing specific patterns.

        Converts the message to lowercase and replaces variable information 
        (URLs, currency, phone numbers, digits) with generic tokens 
        (TAGURL, TAGMONEY, TAGTEL, TAGNUMBER) to improve generalization.

        Args:
            message (str): The raw input text.

        Returns:
            str: The normalized text ready for vectorization.
        """
        # Ensure message is string
        if not isinstance(message, str):
            return str(message)
            
        message = message.lower()
        
        # Patterns defined in the notebook
        money_pattern = r"([€$£]\s?\d[\d,.]*|\d[\d,.]*\s?[€$£])"
        tel_pattern = r"\+?\d[\d\s\-]{6,}\d"
        number_pattern = r'\d+'
        url_pattern = r"https?://\S+|www\.\S+"
        
        # Replacements using generic tokens
        message = re.sub(url_pattern, " TAGURL ", message)
        message = re.sub(money_pattern, " TAGMONEY ", message)
        message = re.sub(tel_pattern, " TAGTEL ", message)
        message = re.sub(number_pattern, " TAGNUMBER ", message)
        
        return message

    def extract_features(self, training_messages, testing_messages, n_features = NB_FEATURES,token_pattern=TOKEN_REGEX):
        """
        Main pipeline for feature engineering (Vectorization).
        
        Args:
            training_messages: Balanced training text (training_messages_balanced from NB)
            testing_messages: Test text (testing_messages from NB)
            
        Returns:
            Tuple of (X_train, X_test)
        """
        logger = get_logger()
        logger.header("FEATURE ENGINEERING (Vectorization)")
        
        with logger.timer("Feature Extraction Pipeline"):
            
            # 2. Initialize Vectorizer 
            logger.substep("Initializing CountVectorizer")
            
            self.vectorizer = CountVectorizer(
                token_pattern=token_pattern,
                max_features=n_features,
                lowercase=True,
                preprocessor=self.preprocess_text, # Includes the cleaning logic
                stop_words="english"
            )
            
            # Log parameters to MLflow
            if mlflow.active_run():
                mlflow.log_params({
                    "vectorizer": "CountVectorizer",
                    "max_features": n_features,
                    "token_pattern": token_pattern,
                    "stop_words": "english"
                })

            # Fit and Transform 
            logger.substep(f"Vectorizing text (Max Features: {n_features})...")
            
            # Fit & Transform on Train
            X_train = self.vectorizer.fit_transform(training_messages)
            
            # Transform on Test (using vocabulary learned from Train)
            X_test = self.vectorizer.transform(testing_messages)
            
            # Store vocabulary for inspection
            self.vocabulary = self.vectorizer.get_feature_names_out()
            
            # Logging results
            logger.info(f"Vocabulary size: {len(self.vocabulary)}", LogLevel.VERBOSE)
            logger.info(f"Train matrix shape: {X_train.shape}", LogLevel.VERBOSE)
            logger.info(f"Test matrix shape: {X_test.shape}", LogLevel.VERBOSE)
            
            if logger.level >= LogLevel.VERBOSE:
                logger.info(f"Example features: {self.vocabulary[:10]}...")

            logger.success("Feature extraction completed successfully")
            
            return X_train, X_test

    def get_feature_names(self):
        """Return the list of feature names (vocabulary) if vectorizer is fitted."""
        if self.vectorizer:
            return self.vectorizer.get_feature_names_out().tolist()
        return []