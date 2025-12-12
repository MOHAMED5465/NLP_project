"""
Model evaluation module for Spam Detection Workshop.

This module provides core evaluation functionality used by the notebook.
It implements custom metric calculations as defined in the workshop exercises.
"""

import pandas as pd
import numpy as np
import mlflow

# Configuration alignée avec ton notebook
N_SPLITS = 5
RANDOM_STATE = 3 

class Evaluator:
    """
    Core evaluator for Spam Detection models.
    Uses custom metric implementations from the notebook (Section 6).
    """
    
    def __init__(self):
        pass

    # FONCTIONS DE METRIQUES DU NOTEBOOK
    
    def _custom_accuracy(self, truth, pred):
        """
        Calculate accuracy as the proportion of correct predictions.
        
        Accuracy measures overall correctness but may not reflect performance
        on individual classes, especially with imbalanced datasets.
        
        Parameters
        ----------
        truth : array-like
            Ground truth labels (0 for ham, 1 for spam)
        pred : array-like  
            Predicted labels from the model
            
        Returns
        -------
        float
            Accuracy score between 0 and 1, where 1 indicates perfect accuracy
            
        Notes
        -----
        Accuracy alone may be misleading for imbalanced datasets where
        a model could achieve high accuracy by always predicting the majority class.
        """
        TP = ((pred == 1) & (truth == 1)).sum()
        FP = ((pred == 1) & (truth == 0)).sum()
        TN = ((pred == 0) & (truth == 0)).sum()
        FN = ((pred == 0) & (truth == 1)).sum()
        return (TP + TN) / (TP + TN + FP + FN)

    def _custom_precision(self, truth, pred, pos_label=1):
        """
        Calculate precision for the positive class (spam).

        Precision measures the proportion of predicted spam messages that are
        actually spam. High precision indicates few false positive errors
        (legitimate messages incorrectly classified as spam).

        Parameters
        ----------
        truth : array-like
            Ground truth labels
        pred : array-like
            Predicted labels from the model  
        pos_label : int or str
            Label that represents the positive class (spam)
            
        Returns
        -------
        float
            Precision score between 0 and 1, where 1 indicates perfect precision
            
        Notes
        -----
        Precision is especially important in spam detection to minimize
        false positives that could cause users to miss important messages.
        """
        TP = ((pred == 1) & (truth == 1)).sum()
        FP = ((pred == 1) & (truth == 0)).sum()
        return TP/(TP+FP)

    def _custom_recall(self, truth, pred, pos_label=1):
        """
        Calculate recall for the positive class (spam).
        
        Recall measures the proportion of actual spam messages that the model
        correctly identifies. High recall indicates the model catches most
        spam with few false negative errors.
        
        Parameters
        ----------
        truth : array-like
            Ground truth labels
        pred : array-like
            Predicted labels from the model
        pos_label : int or str  
            Label that represents the positive class (spam)
            
        Returns
        -------
        float
            Recall score between 0 and 1, where 1 indicates perfect recall
            
        Notes
        -----
        Recall is crucial in spam detection to ensure most unwanted messages
        are filtered out, protecting users from spam content.
        """
        TP = ((pred == 1) & (truth == 1)).sum()
        FP = ((pred == 1) & (truth == 0)).sum()
        TN = ((pred == 0) & (truth == 0)).sum()
        FN = ((pred == 0) & (truth == 1)).sum()
        return TP/(TP+FN)
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calcule les métriques en utilisant tes fonctions personnalisées.
        """
        # Appel de tes fonctions définies ci-dessus
        acc = self._custom_accuracy(y_true, y_pred)
        prec = self._custom_precision(y_true, y_pred, pos_label=1)
        rec = self._custom_recall(y_true, y_pred, pos_label=1)
        
        metrics = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec
        }
        return metrics