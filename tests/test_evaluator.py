"""
Technical validation tests for Spam Detection Evaluator class.

These tests validate the model evaluation functionality including
metrics calculation (accuracy, precision, recall) and internal logic.
"""

import numpy as np
import pytest
from pipeline.evaluator import Evaluator

class TestEvaluator:
    """Test suite for Evaluator technical validation."""
    
    def test_calculate_metrics_basic(self, sample_classification_predictions):
        """Test basic classification metrics calculation."""
        evaluator = Evaluator()
        y_true, y_pred = sample_classification_predictions
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Assertions
        assert isinstance(metrics, dict), "Should return dictionary"
        assert 'accuracy' in metrics, "Should include Accuracy"
        assert 'precision' in metrics, "Should include Precision"
        assert 'recall' in metrics, "Should include Recall"
        
        # Check metric types and ranges [0, 1]
        for key in ['accuracy', 'precision', 'recall']:
            assert isinstance(metrics[key], (int, float)), f"{key} should be numeric"
            assert 0 <= metrics[key] <= 1, f"{key} should be between 0 and 1"
    
    def test_calculate_metrics_perfect_predictions(self):
        """Test metrics with perfect predictions (All correct)."""
        evaluator = Evaluator()
        
        # Perfect predictions (3 Ham, 3 Spam)
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 1])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Assertions for perfect predictions
        assert metrics['accuracy'] == 1.0, "Accuracy should be 1.0"
        assert metrics['precision'] == 1.0, "Precision should be 1.0"
        assert metrics['recall'] == 1.0, "Recall should be 1.0"

    def test_calculate_metrics_worst_case(self):
        """Test metrics with worst predictions (All wrong)."""
        evaluator = Evaluator()
        
        # Inverted predictions
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.0, "Accuracy should be 0.0"
        assert metrics['precision'] == 0.0, "Precision should be 0.0"
        assert metrics['recall'] == 0.0, "Recall should be 0.0"

    def test_calculate_metrics_zero_division_handling(self):
        """
        Test that metrics handle zero division gracefully (e.g., no positive predictions).
        """
        evaluator = Evaluator()
        
        # Case 1: Model predicts no spam (TP + FP = 0) -> Precision denom is 0
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Precision should be handled (usually 0 when undefined in this context)
        # Recall: TP / (TP+FN) = 0 / 2 = 0
        assert metrics['precision'] == 0.0, "Precision should be 0.0 when no positive predictions"
        assert metrics['recall'] == 0.0, "Recall should be 0.0"
        assert metrics['accuracy'] == 0.5, "Accuracy should be 0.5 (2 correct out of 4)"

    def test_custom_accuracy_logic(self):
        """Test the internal _custom_accuracy method logic."""
        evaluator = Evaluator()
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0])
        # Correct: Index 0 and 1. Incorrect: Index 2 and 3. Accuracy = 0.5
        
        acc = evaluator._custom_accuracy(y_true, y_pred)
        assert acc == 0.5

    def test_custom_precision_logic(self):
        """Test the internal _custom_precision method logic."""
        evaluator = Evaluator()
        y_true = np.array([0, 1, 0, 0])
        y_pred = np.array([0, 1, 1, 0])
        # TP: Index 1 (True=1, Pred=1) -> 1
        # FP: Index 2 (True=0, Pred=1) -> 1
        # Precision = TP / (TP + FP) = 1 / 2 = 0.5
        
        prec = evaluator._custom_precision(y_true, y_pred)
        assert prec == 0.5

    def test_custom_recall_logic(self):
        """Test the internal _custom_recall method logic."""
        evaluator = Evaluator()
        y_true = np.array([1, 1, 1, 0])
        y_pred = np.array([1, 0, 0, 0])
        # TP: Index 0 -> 1
        # FN: Index 1 and 2 -> 2
        # Recall = TP / (TP + FN) = 1 / 3 = 0.333...
        
        rec = evaluator._custom_recall(y_true, y_pred)
        assert np.isclose(rec, 1/3), "Recall calculation is incorrect"

    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = Evaluator()
        assert evaluator is not None
        assert hasattr(evaluator, 'calculate_metrics')

def run_evaluator_tests():
    """
    Function to run all Evaluator tests programmatically.
    """
    import pytest
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("✅ All Evaluator tests passed!")
        return True
    else:
        print("❌ Some Evaluator tests failed!")
        return False

if __name__ == "__main__":
    run_evaluator_tests()