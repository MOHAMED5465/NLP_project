"""
Model evaluation module for Spam Detection Workshop.

This module provides core evaluation functionality used by the notebook.
It implements custom metric calculations as defined in the workshop exercises.
"""

import numpy as np


class Evaluator:
    """
    Core evaluator for Spam Detection models.
    Uses custom metric implementations from the notebook (Section 6).
    """
    
    def __init__(self):
        pass

    # --------------------------
    #     CUSTOM METRICS
    # --------------------------

    def _custom_accuracy(self, truth, pred):
        """
        Calculate accuracy: (TP + TN) / total
        """
        TP = ((pred == 1) & (truth == 1)).sum()
        FP = ((pred == 1) & (truth == 0)).sum()
        TN = ((pred == 0) & (truth == 0)).sum()
        FN = ((pred == 0) & (truth == 1)).sum()

        total = TP + TN + FP + FN
        return (TP + TN) / total if total > 0 else 0.0

    def _custom_precision(self, truth, pred, pos_label=1):
        """
        Precision = TP / (TP + FP)
        Should return 0.0 if TP + FP == 0 (no positive predictions)
        """
        TP = ((pred == pos_label) & (truth == pos_label)).sum()
        FP = ((pred == pos_label) & (truth != pos_label)).sum()

        if TP + FP == 0:
            return 0.0   # REQUIRED BY TESTS

        return TP / (TP + FP)

    def _custom_recall(self, truth, pred, pos_label=1):
        """
        Recall = TP / (TP + FN)
        Should return 0.0 if TP + FN == 0 (no actual positives)
        """
        TP = ((pred == pos_label) & (truth == pos_label)).sum()
        FN = ((pred != pos_label) & (truth == pos_label)).sum()

        if TP + FN == 0:
            return 0.0

        return TP / (TP + FN)
    def _custom_f1(self, truth, pred, pos_label=1):
        """
        returns the f1 score"""
        precision = self._custom_precision(truth, pred, pos_label=1)
        recall = self._custom_recall(truth, pred, pos_label=1)
        f1 = 2*(precision*recall)/(precision+recall)
        return f1
    # --------------------------
    #     METRICS WRAPPER
    # --------------------------

    def calculate_metrics(self, y_true, y_pred):
        """
        Compute metrics using the custom implementations.
        """
        acc = self._custom_accuracy(y_true, y_pred)
        prec = self._custom_precision(y_true, y_pred, pos_label=1)
        rec = self._custom_recall(y_true, y_pred, pos_label=1)
        f1 = self._custom_f1(y_true, y_pred, pos_label=1)
        return {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
