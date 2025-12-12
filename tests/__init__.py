"""
Spam Detection ML Pipeline - Test Suite

This package contains comprehensive tests for validating the technical implementation
of the Spam Detection ML Pipeline components.

Test Structure:
- test_data_processor.py: Validation for DataProcessor (Loading, Splitting, Balancing)
- test_feature_engineer.py: Validation for FeatureEngineer (Preprocessing, Vectorization)
- test_model_trainer.py: Validation for ModelTrainer (Training, Prediction, Persistence)
- test_evaluator.py: Validation for Evaluator (Metrics: Accuracy, Precision, Recall)

Usage:
    # Run all tests
    python scripts/run_tests.py
    
    # Run specific test module
    python scripts/run_tests.py --module data_processor
"""

__version__ = "1.0.0"
__author__ = "Spam Detection Workshop - Test Suite"

# --- Import DataProcessor Tests ---
try:
    from .test_data_processor import TestDataProcessor, run_dataprocessor_tests
    DATAPROCESSOR_AVAILABLE = True
except ImportError:
    DATAPROCESSOR_AVAILABLE = False

# --- Import FeatureEngineer Tests ---
try:
    from .test_feature_engineer import TestFeatureEngineer, run_feature_engineer_tests
    FEATURE_ENGINEER_AVAILABLE = True
except ImportError:
    FEATURE_ENGINEER_AVAILABLE = False

# --- Import ModelTrainer Tests ---
try:
    from .test_model_trainer import TestModelTrainer, run_model_trainer_tests
    MODEL_TRAINER_AVAILABLE = True
except ImportError:
    MODEL_TRAINER_AVAILABLE = False

# --- Import Evaluator Tests ---
try:
    from .test_evaluator import TestEvaluator, run_evaluator_tests
    EVALUATOR_AVAILABLE = True
except ImportError:
    EVALUATOR_AVAILABLE = False


__all__ = [
    'TestDataProcessor', 'run_dataprocessor_tests',
    'TestFeatureEngineer', 'run_feature_engineer_tests',
    'TestModelTrainer', 'run_model_trainer_tests',
    'TestEvaluator', 'run_evaluator_tests',
]


def get_available_test_modules():
    """
    Get list of available test modules.
    
    Returns:
        dict: Dictionary mapping module names to their availability status
    """
    modules = {
        'data_processor': DATAPROCESSOR_AVAILABLE,
        'feature_engineer': FEATURE_ENGINEER_AVAILABLE,
        'model_trainer': MODEL_TRAINER_AVAILABLE,
        'evaluator': EVALUATOR_AVAILABLE,
    }
    return modules


def run_all_available_tests():
    """
    Run all available test modules in a logical order.
    
    Returns:
        dict: Results of each test module execution (True/False/Error)
    """
    results = {}
    
    print("🚀 Starting Test Suite Execution...\n")
    
    # 1. Test Data Processor (Foundation)
    if DATAPROCESSOR_AVAILABLE:
        print(">> Running DataProcessor Tests...")
        try:
            results['data_processor'] = run_dataprocessor_tests()
        except Exception as e:
            results['data_processor'] = f"Error: {str(e)}"
    else:
        print("!! DataProcessor Tests not found.")

    # 2. Test Feature Engineer (Depends on raw text)
    if FEATURE_ENGINEER_AVAILABLE:
        print("\n>> Running FeatureEngineer Tests...")
        try:
            results['feature_engineer'] = run_feature_engineer_tests()
        except Exception as e:
            results['feature_engineer'] = f"Error: {str(e)}"
    else:
        print("!! FeatureEngineer Tests not found.")

    # 3. Test Model Trainer (Depends on vectors)
    if MODEL_TRAINER_AVAILABLE:
        print("\n>> Running ModelTrainer Tests...")
        try:
            results['model_trainer'] = run_model_trainer_tests()
        except Exception as e:
            results['model_trainer'] = f"Error: {str(e)}"
    else:
        print("!! ModelTrainer Tests not found.")

    # 4. Test Evaluator (Independent logic)
    if EVALUATOR_AVAILABLE:
        print("\n>> Running Evaluator Tests...")
        try:
            results['evaluator'] = run_evaluator_tests()
        except Exception as e:
            results['evaluator'] = f"Error: {str(e)}"
    else:
        print("!! Evaluator Tests not found.")
    
    print("\n🏁 Test Execution Completed.")
    return results