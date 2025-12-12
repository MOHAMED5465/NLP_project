"""
Technical validation tests for Spam Detection DataProcessor class.

These tests validate the data loading, splitting strategies, and 
balancing logic without focusing on ML performance.
"""

import pandas as pd
import pytest
from pipeline.data_processor import DataProcessor
from utils.config import TARGET_COL, MESSAGE_COL, TRAIN_TEST_SPLIT_SIZE

class TestDataProcessor:
    """Test suite for DataProcessor technical validation."""

    @pytest.fixture
    def mock_data(self, tmp_path, monkeypatch):
        """
        Create mock CSV files for SMS and Email data and patch the paths.
        """
        # Create mock SMS data (imbalanced)
        sms_data = pd.DataFrame({
            MESSAGE_COL: [f"SMS {i}" for i in range(10)],
            TARGET_COL: [0]*8 + [1]*2  # 8 Ham, 2 Spam
        })

        # Create mock Email data
        email_data = pd.DataFrame({
            MESSAGE_COL: [f"Email {i}" for i in range(10)],
            TARGET_COL: [0]*5 + [1]*5  # 5 Ham, 5 Spam
        })

        # Save to temp files
        sms_path = tmp_path / "sms_spam.csv"
        email_path = tmp_path / "email_spam.csv"

        sms_data.to_csv(sms_path, sep=';', index=False)
        email_data.to_csv(email_path, index=False)

        # Patch the configuration variables in data_processor
        monkeypatch.setattr('pipeline.data_processor.DATA_PATH', tmp_path)
        monkeypatch.setattr('pipeline.data_processor.DATA_SMS', "sms_spam.csv")
        monkeypatch.setattr('pipeline.data_processor.DATA_EMAIL', "email_spam.csv")

        return sms_data, email_data

    def test_load_data_combined(self, mock_data):
        """Test default loading (combined strategy)."""
        processor = DataProcessor()
        X_train, X_test, y_train, y_test = processor.load_data(splitting_method="train_eval_combined")

        total_samples = 20  # 10 SMS + 10 Email
        expected_test_size = int(total_samples * TRAIN_TEST_SPLIT_SIZE)
        expected_train_size = total_samples - expected_test_size

        assert len(X_train) + len(X_test) == total_samples
        assert abs(len(X_test) - expected_test_size) <= 1
        assert processor.sms_data is not None
        assert processor.email_data is not None

    def test_load_data_sms_only(self, mock_data):
        """Test loading with SMS only strategy."""
        processor = DataProcessor()
        X_train, X_test, y_train, y_test = processor.load_data(splitting_method="train_eval_sms")

        assert len(X_train) + len(X_test) == 10
        assert X_train.iloc[0].startswith("SMS")

    def test_load_data_transfer_learning(self, mock_data):
        """Test transfer learning strategy (Train on SMS, Test on Email)."""
        processor = DataProcessor()
        X_train, X_test, y_train, y_test = processor.load_data(splitting_method="train_sms_eval_email")

        assert len(X_train) == 10
        assert X_train.iloc[0].startswith("SMS")
        assert len(X_test) == 10
        assert X_test.iloc[0].startswith("Email")

    def test_balance_oversampling(self):
        """Test oversampling of minority class."""
        processor = DataProcessor()

        messages = pd.Series([f"msg {i}" for i in range(12)])
        labels = pd.Series([0]*10 + [1]*2)

        bal_msgs, bal_labels = processor.balance(messages, labels)

        counts = bal_labels.value_counts()
        assert counts[0] == 10
        assert counts[1] == 10
        assert len(bal_labels) == 20

    def test_balance_already_balanced(self):
        """Test that balanced data remains unchanged."""
        processor = DataProcessor()

        messages = pd.Series([f"msg {i}" for i in range(10)])
        labels = pd.Series([0]*5 + [1]*5)

        bal_msgs, bal_labels = processor.balance(messages, labels)

        counts = bal_labels.value_counts()
        assert len(bal_labels) == 10
        assert counts[0] == 5
        assert counts[1] == 5

    def test_preprocess_data_pipeline(self, mock_data):
        """Test the full preprocessing pipeline (Load + Split + Balance)."""
        processor = DataProcessor()

        X_train_raw, X_test_raw, y_train_raw, y_test_raw = processor.load_data(splitting_method="train_eval_combined")
        X_train, X_test, y_train, y_test = processor.preprocess_data(
            X_train_raw, X_test_raw, y_train_raw, y_test_raw
        )

        train_counts = y_train.value_counts()
        assert train_counts[0] == train_counts[1], "Training data should be balanced"
        assert len(X_test) == len(X_test_raw), "Testing data should remain unchanged"

    def test_error_if_data_not_loaded(self):
        """Test error when calling preprocessing without loading data."""
        processor = DataProcessor()
        with pytest.raises(ValueError, match="Data must be loaded first"):
            processor.preprocess_data(None, None, None, None)


def run_dataprocessor_tests():
    """Run all DataProcessor tests programmatically."""
    import pytest
    result = pytest.main([__file__, "-v", "--tb=short"])

    if result == 0:
        print("✅ All DataProcessor tests passed!")
        return True
    else:
        print("❌ Some DataProcessor tests failed!")
        return False


if __name__ == "__main__":
    run_dataprocessor_tests()
