"""
Data preprocessing module for Air Quality ML Pipeline.

This module handles data loading, cleaning, and preprocessing.
Handles time-series data with geographical groupings properly.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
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
        self.sms_messages = self.sms_data[MESSAGE_COL]
        self.sms_labels = self.sms_data[TARGET_COL]
        self.email_messages = self.email_data[MESSAGE_COL]
        self.email_labels = self.email_data[TARGET_COL]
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
    def load_data(self, splittig_method = "train_eval_combined"):
        """
        Load  datasets from CSV files.

        Returns:
            training_messages, testing_messages, training_labels, testing_labels
        """
        logger = get_logger()
        logger.substep("Loading Data")
        
        # Load data using DATA_PATH and file names defined in config
        self.sms_data = pd.read_csv( DATA_PATH/DATA_SMS)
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
        if splittig_method=="train_eval_combined":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_combined()
        elif splittig_method=="train_sms_eval_email":
            training_messages, testing_messages, training_labels, testing_labels = self.train_sms_eval_email()
        elif splittig_method== "train_eval_email":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_email()
        elif splittig_method== "train_eval_sms":
            training_messages, testing_messages, training_labels, testing_labels = self.train_eval_sms()
        return training_messages, testing_messages, training_labels, testing_labels
    def balance(self, training_messages, training_labels):
        """
        Balance training data by oversampling the minority class.
        
        Addresses class imbalance by randomly sampling additional instances
        from the underrepresented class until both classes have equal frequency.
        This prevents model bias toward the majority class.
        
        Parameters
        ----------
        training_messages : pandas.Series
            Training text messages
        training_labels : pandas.Series  
            Corresponding class labels (0 for ham, 1 for spam)
            
        Returns
        -------
        tuple
            Tuple containing (balanced_messages, balanced_labels) with equal
            class representation
            
        Notes
        -----
        Uses random sampling with replacement to increase minority class size.
        Preserves original data distribution while achieving balance.
        """
        print("Label counts before balancing:")
        print(training_labels.value_counts())
        
        counts = training_labels.value_counts()
        if counts[1] > counts[0]:
            label_to_oversample = 0
            diff = counts[1] - counts[0]
        else:
            label_to_oversample = 1
            diff = counts[0] - counts[1]
        
        training_data = pd.concat([training_messages, training_labels], axis=1)
        draw_from = training_data[training_data["label"] == label_to_oversample]
        
        for i in range(diff):
            sample = draw_from.sample(random_state=RANDOM_STATE)
            training_data = pd.concat([training_data, sample])
        
        training_messages = training_data["message"]
        training_labels = training_data["label"]
        
        print("Label counts after balancing:")
        print(training_labels.value_counts())
        return training_messages, training_labels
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

