import pandas as pd
from src.pipeline.feature_engineer import FeatureEngineer

class TestFeatureEngineer:

    def setup_method(self):
        """Initialize FeatureEngineer before each test"""
        self.fe = FeatureEngineer()

    # -------------------------------
    # TEST PREPROCESS_TEXT
    # -------------------------------
    def test_preprocess_text(self):
        text = "Call me at +1234567890 and visit http://example.com"
        processed = self.fe.preprocess_text(text)
        # Vérifie que les tags génériques sont insérés
        assert "TAGTEL" in processed
        assert "TAGURL" in processed

    def test_preprocess_text_numbers_money(self):
        text = "I owe $1000 and 42 apples"
        processed = self.fe.preprocess_text(text)
        assert "TAGMONEY" in processed
        assert "TAGNUMBER" in processed

    # -------------------------------
    # TEST EXTRACT_FEATURES
    # -------------------------------
    def test_extract_features(self):
        train = pd.Series(["This is spam", "Hello world"])
        test = pd.Series(["Spam message here"])
        X_train, X_test = self.fe.extract_features(train, test, n_features=5)
        # Vérifie la forme des matrices
        assert X_train.shape[0] == 2
        assert X_test.shape[0] == 1
        # Vérifie que le vocabulaire est bien rempli
        assert len(self.fe.get_feature_names()) > 0
