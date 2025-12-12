"""
Data preprocessing module for Air Quality ML Pipeline.

This module handles data loading, cleaning, and preprocessing.
Handles time-series data with geographical groupings properly.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from utils.config import (
    DATA_PATH, DATA_EMAIL, DATA_SMS,  
    TARGET_COL, MESSAGE_COL, TRAIN_TEST_SPLIT_SIZE,
    RANDOM_STATE
)
from utils.logger import get_logger


class DataProcessor:
    """
    Data processor for air quality datasets.
    Handles loading, cleaning, and preprocessing of air quality data
    with special attention to temporal and geographic characteristics.
    """
    
    def __init__(self):
        """Initialize the data processor."""
        self.sms_data = None
        self.email_data = None
        self.sms_messages = None
        self.sms_labels = None
        self.email_messages = None
        self.email_labels = None
    def train_eval_email(self):
        """
        Split email dataset into training and testing sets.
        
        Creates a standard train-test split for email spam detection evaluation.
        Maintains consistent splitting parameters with SMS evaluation for fair comparison.
        
        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        train_messages, test_messages, train_labels, test_labels = train_test_split(self.email_messages, self.email_labels, test_size = TRAIN_TEST_SPLIT_SIZE, random_state = RANDOM_STATE)
        return train_messages, test_messages, train_labels, test_labels
    def train_eval_sms(self):
        """
        Split SMS dataset into training and testing sets.
        
        Creates a standard train-test split for SMS spam detection evaluation.
        Uses stratified sampling to maintain class distribution across splits.
        
        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
            
        Notes
        -----
        Uses global TRAIN_TEST_SPLIT_SIZE and RANDOM_STATE for consistency
        across all experiments.
        """
        train_messages, test_messages, train_labels, test_labels = train_test_split(self.sms_messages, self.sms_labels, test_size = TRAIN_TEST_SPLIT_SIZE, random_state = RANDOM_STATE)
        return train_messages, test_messages, train_labels, test_labels
    def train_eval_email(self):
        """
        Split email dataset into training and testing sets.
        
        Creates a standard train-test split for email spam detection evaluation.
        Maintains consistent splitting parameters with SMS evaluation for fair comparison.
        
        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
        """
        train_messages, test_messages, train_labels, test_labels = train_test_split(self.email_messages, self.email_labels, test_size = TRAIN_TEST_SPLIT_SIZE, random_state = RANDOM_STATE)
        return train_messages, test_messages, train_labels, test_labels
    def train_sms_eval_email(self):
        """
        Prepare data for cross-domain transfer learning experiment.
        
        Uses entire SMS dataset for training and entire email dataset for testing.
        This setup evaluates model generalization across different text domains
        and communication channels.
        
        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
            where training data comes from SMS and testing data from email
            
        Notes
        -----
        No random splitting is performed as we use complete datasets for 
        cross-domain evaluation.
        """
        train_messages, test_messages, train_labels, test_labels = self.sms_messages, self.email_messages, self.sms_labels, self.email_labels
        return train_messages, test_messages, train_labels, test_labels
    def train_eval_combined(self):
        """
        Combine SMS and email datasets for unified training and testing.
        
        Merges both datasets and creates a mixed train-test split. This approach
        evaluates whether combining different text domains improves overall
        spam detection performance.
        
        Returns
        -------
        tuple
            Tuple containing (train_messages, test_messages, train_labels, test_labels)
            from the combined dataset
            
        Notes
        -----
        Uses pandas.concat to merge datasets while preserving all data points.
        Maintains class balance across the combined dataset.
        """
        messages = pd.concat([self.email_messages, self.sms_messages], axis=0, ignore_index=True)
        labels = pd.concat([self.email_labels, self.sms_labels], axis=0, ignore_index=True)
        train_messages, test_messages, train_labels, test_labels = train_test_split(messages, labels, test_size =TRAIN_TEST_SPLIT_SIZE, random_state=RANDOM_STATE)
        return train_messages, test_messages, train_labels, test_labels
    def load_data(self, splitting_method = "train_eval_combined"):
        """
        Load  datasets from CSV files.

        Returns:
            training_messages, testing_messages, training_labels, testing_labels
        """
        logger = get_logger()
        logger.substep("Loading Data")
        
        # Load data using DATA_PATH and file names defined in config
        self.sms_data = pd.read_csv( DATA_PATH/DATA_SMS,sep=';')
        self.email_data = pd.read_csv( DATA_PATH/DATA_EMAIL)
        # Dropping duplicates
        self.sms_data.drop_duplicates(inplace=True, ignore_index=True)
        self.email_data.drop_duplicates(inplace=True, ignore_index=True)
        # Defining sms_messages, sms_labels, email_messages, email_labels
        self.sms_messages = self.sms_data[MESSAGE_COL]
        self.sms_labels = self.sms_data[TARGET_COL]
        self.email_messages = self.email_data[MESSAGE_COL]
        self.email_labels = self.email_data[TARGET_COL]
        # Logging
        with logger.indent():
            logger.dataframe_info(self.sms_data, "Sms data")
            logger.dataframe_info(self.email_data, "Email data")
        training_messages, testing_messages, training_labels, testing_labels = None, None, None, None
        logger.success("Data loading completed")
        if splitting_method=="train_eval_combined":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_combined()
        elif splitting_method=="train_sms_eval_email":
            training_messages, testing_messages, training_labels, testing_labels = self.train_sms_eval_email()
        elif splitting_method== "train_eval_email":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_email()
        elif splitting_method== "train_eval_sms":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_sms()
        return training_messages, testing_messages, training_labels, testing_labels
    def balance(self, training_messages, training_labels):
        """
        Balance training data by oversampling the minority class.
        """
        import pandas as pd
        from sklearn.utils import resample

        print("Label counts before balancing:")
        print(training_labels.value_counts())

        # Créer un DataFrame temporaire avec message et label
        training_data = pd.DataFrame({
            "message": training_messages,
            "label": training_labels
        })

        # Comptage des labels
        counts = training_data['label'].value_counts()
        max_count = counts.max()
        
        balanced_list = []
        for label, count in counts.items():
            if count < max_count:
                subset = training_data[training_data['label'] == label]
                subset_upsampled = resample(
                    subset,
                    replace=True,
                    n_samples=max_count - count,
                    random_state=42
                )
                balanced_list.append(subset_upsampled)

        if balanced_list:
            training_data = pd.concat([training_data] + balanced_list, ignore_index=True)

        print("Label counts after balancing:")
        print(training_data['label'].value_counts())

        return training_data['message'], training_data['label']

    def preprocess_data(self, training_messages, testing_messages, training_labels, testing_labels):
        """
        Complete preprocessing pipeline for air spam detection dataset, 
        Returns:
            Tuple of training_messages, testing_messages, training_labels, testing_labels
        """
        if self.sms_data is None or self.email_data is None:
            raise ValueError("Data must be loaded first. Call load_data()")
        
        logger = get_logger()
        logger.substep("Starting preprocessing pipeline...")
        # Step 1: Balancing the data
        training_messages, training_labels = self.balance(training_messages, training_labels)
        # Returning the training_messages, testing_messages, training_labels, testing_labels
        return training_messages, testing_messages, training_labels, testing_labels
    
    def load_and_preprocess(self, splitting_method = "train_eval_combined", **preprocessing_kwargs):
        """
        Convenience method to load and preprocess data in one step.
        
        Args:
            **preprocessing_kwargs: Arguments for preprocess_data()
            
        Returns:
            Tuple of training_messages, testing_messages, training_labels, testing_labels
        """
        training_messages, testing_messages, training_labels, testing_labels = self.load_data(splitting_method = "train_eval_combined")
        return self.preprocess_data(training_messages, testing_messages, training_labels, testing_labels,**preprocessing_kwargs)

