# Spam Detection ML Pipeline

## Context & Business Understanding
- A machine learning pipeline for text classification to detect spam in SMS and Email messages. The repository implements a full NLP workflow (text preprocessing → tokenization → vectorization → model training → evaluation) and integrates MLflow for experiment tracking and model versioning.

### Overview
- This project develops binary classification models to distinguish between legitimate ("Ham") and unsolicited ("Spam") messages. Leveraging Natural Language Processing (NLP) techniques for feature extraction, the pipeline addresses key challenges such as class imbalance and domain adaptation.

- Datasets & Experimental StrategyThe pipeline utilizes two distinct datasets: one consisting of Emails and the other of SMS messages. To evaluate model robustness and generalization, four comparative approaches were implemented:
    - Email Baseline: Train on Emails -> Test on Emails.
    - SMS Baseline: Train on SMS -> Test on SMS.
    - Domain Transfer: Train on Emails -> Test on SMS.
    - Combined Strategy: Train on a merged dataset (Email + SMS) -> Test on combined data.

- The pipeline was developed with three goals in mind:

  - **Robust Text Processing:** Implement custom tokenization and cleaning strategies to handle noise in SMS/Email data.
  - **Class Imbalance Management:** Address the scarcity of spam examples using oversampling techniques to prevent model bias.
  - **Production Readiness:** Track experiments, vectorizer configurations, and model metrics using MLflow to ensure reproducibility.

### Dataset Description

- **Sources:** A collection of SMS messages and a separate dataset of Email messages, labeled as either `0` (Ham) or `1` (Spam).

- The dataset covers two distinct communication domains, allowing for testing model generalization and transfer learning capabilities.

- **Structure:**
  - **SMS Dataset:** Short, informal text messages with abbreviations and slang.
  - **Email Dataset:** Longer, more structured text with headers and formal language.
  - **Target:** Binary Classification (0: Ham, 1: Spam).

### Key Features

**Text Preprocessing & Engineering:**
- **Tokenization:** Custom Regex-based extraction (`[A-Za-z0-9][A-Za-z0-9]+`) to filter out noise and single characters.
- **Normalization:** Lowercasing to ensure case-insensitivity.
- **Stop-word Removal:** Elimination of common English words (e.g., "the", "is") using Scikit-learn's built-in lists.
- **Vectorization:** Transformation of text into numerical feature vectors using **CountVectorizer** (Bag-of-Words approach).

**Metadata & Engineered Features:**
- **Message Length:** (Implicitly captured via token counts).
- **Special Pattern Tags:** Replacement of numbers, currency symbols, and URLs with generic tokens (e.g., `TAGNUMBER`, `TAGMONEY`, `TAGURL`) to aid generalization.

---

## Project Structure
```text
spam_detection/
├── code/                 # Notebooks for exploration
│   └── spam_detection.ipynb
├── data/                 # Raw datasets
│   ├── sms_spam.csv
│   └── email_spam.csv
├── mlruns/               # MLflow logs and artifacts
├── scripts/              # Executable scripts
│   ├── run_pipeline.py
│   └── run_tests.py
├── src/                  # Source code
│   ├── pipeline/         # ML Pipeline components
│   │   ├── data_processor.py   # Cleaning & Split
│   │   ├── feature_engineer.py # Vectorization
│   │   ├── model_trainer.py    # Training & Prediction
│   │   └── evaluator.py        # Custom Metrics (Acc, Prec, Rec)
│   └── utils/            # Utilities
│       ├── config.py
│       ├── evaluation_utils.py # Visualization (Confusion Matrix, ROC)
│       └── logger.py
├── tests/                # Unit tests
│   ├── conftest.py
│   ├── test_model_trainer.py
│   └── test_evaluator.py
└── README.md             # Documentation