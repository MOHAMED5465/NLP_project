# Spam Detection ML Pipeline

An NLP-based machine learning pipeline to classify emails and SMS messages as spam or non-spam.

## Context

Email and SMS are essential communication tools in everyday life. However, their widespread use has led to an increasing amount of spam messages. These messages are often related to advertising, phishing, or fraud, and they can reduce productivity and create security risks.  
Machine learning offers effective solutions to automatically detect and filter spam. This project implements a complete NLP pipeline to address this problem using real-world email and SMS data.

## Business Objectives

The goal of this project is to build a reliable machine learning pipeline that:

- Accurately classifies messages as spam or non-spam  
- Prioritizes high precision, since legitimate and important messages should not be incorrectly classified as spam  

## Overview

This project focuses on binary text classification to distinguish legitimate messages from spam. It relies on Natural Language Processing techniques for text normalization and feature extraction. Several training and evaluation strategies are explored to assess robustness, generalization, and cross-domain performance between email and SMS data.

## Datasets

The pipeline uses two real-world datasets:

- **Email dataset**: contains labeled email messages (spam or non-spam). This dataset also includes metadata such as sender, receiver, and sending date, but only the message text is used for prediction.
- **SMS dataset**: contains labeled SMS messages (spam or non-spam), without additional metadata.

Duplicate messages are removed before training to ensure data quality.

## Solution Strategy

To evaluate model performance and generalization, four experimental strategies are implemented:

- **Email Baseline**: train on email messages and test on email messages  
- **SMS Baseline**: train on SMS messages and test on SMS messages  
- **Domain Transfer**: train on SMS messages and test on email messages  
- **Combined Strategy**: train and test on a merged dataset containing both email and SMS messages  

## Key Components

The project is structured as a modular pipeline to ensure clarity, reusability, and easy experimentation.

### Pipeline Components (`src/pipeline`)

| Component | Description |
|--------|-------------|
| **DataProcessor** | Loads email and SMS datasets, removes duplicates, applies different splitting strategies, and balances the training data using oversampling of the minority class. |
| **FeatureEngineer** | Preprocesses raw text and converts messages into numerical features using a CountVectorizer with a fixed vocabulary size. |
| **ModelTrainer** | Trains machine learning models (currently logistic regression), manages trained models, and generates predictions. |
| **Evaluator** | Computes custom evaluation metrics such as accuracy, precision, recall, and F1-score using explicit implementations. |

### Utilities (`src/utils`)

| Utility | Purpose |
|------|---------|
| **config.py** | Centralizes all configuration parameters such as data paths, feature size, model settings, and MLflow configuration. |
| **logger.py** | Provides a structured and hierarchical logging system with different verbosity levels to track pipeline execution. |
| **evaluation_utils.py** | Offers advanced evaluation tools, including confusion matrices, ROC curves, and feature importance analysis. |
| **utils.py** | Contains helper functions used across the pipeline, such as data validation and formatted summaries. |

### Experiments and Models (`mlruns`)

All experiments, metrics, parameters, and trained models are tracked using MLflow.  
Each training run is stored with its configuration and results, allowing comparison between different strategies and model versions. The final trained models are versioned and registered for reproducibility.

## Overall Methodology

The pipeline follows a clear and reproducible workflow from raw data to model registration.

### 1. Data Loading and Splitting

- Email and SMS datasets are loaded from CSV files.
- Duplicate messages are removed.
- Messages and labels are extracted based on configuration.
- One of the predefined splitting strategies is applied:
  - Email only
  - SMS only
  - Cross-domain (SMS to Email)
  - Combined dataset

### 2. Data Balancing

- The training dataset is analyzed for class imbalance.
- Oversampling is applied to the minority class to ensure balanced training data.
- The test dataset remains unchanged to reflect real-world distributions.

### 3. Text Preprocessing and Feature Engineering

Each message undergoes normalization before vectorization:

- Conversion to lowercase
- Replacement of variable patterns with generic tokens:
  - URLs → `TAGURL`  
  - Monetary values → `TAGMONEY`  
  - Phone numbers → `TAGTEL`  
  - Numbers → `TAGNUMBER`  

Messages are then converted into numerical representations using a **CountVectorizer** with:
- A fixed maximum number of features
- A custom tokenization pattern
- English stop-word removal

### 4. Model Training

- A logistic regression classifier is trained on the vectorized training data.
- Training performance is evaluated using custom metrics.
- The trained model is stored internally for later use.

### 5. Model Evaluation

- Predictions are generated on the test dataset.
- The following metrics are computed:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Optional detailed evaluation includes confusion matrices, ROC curves, and feature importance analysis.

### 6. Experiment Tracking and Model Registration

- All parameters, metrics, and datasets are logged to MLflow when enabled.
- The final model is logged with an input-output signature.
- Each model version is registered and stored for future reuse and comparison.

## MLflow Experiments and Results Analysis

This section summarizes the experiments tracked with MLflow. Each run corresponds to a different data splitting strategy or configuration change. The objective is to understand how model performance varies depending on the training data, feature size, and text tokenization choices.

---

## I. Combined Dataset Strategy (`train_eval_combined`)

This strategy trains and evaluates the model on a merged dataset containing both email and SMS messages. It represents the most general use case.

### I.1 Default Configuration

**Configuration**
- Model: Logistic Regression  
- Number of features: 5000  
- Iterations: 10000  

**Results**
- Accuracy: 0.971  
- Precision: 0.965  
- Recall: 0.911
- F1-score: 0.937  

**Analysis**

The model achieves strong overall performance with high precision and accuracy. This indicates that most spam predictions are correct, which is important to avoid misclassifying legitimate messages. Recall is slightly lower, meaning some spam messages are missed, but this trade-off remains acceptable for a spam detection system.

![](images/I-1-1.jpeg)
![](images/I-1-2.jpeg)

---

### I.2 Reduced Feature Space

**Configuration**
- Model: Logistic Regression  
- Number of features: 2500 
- Iterations: 10000  

**Results**
- Accuracy: 0.967
- Precision: 0.955  
- Recall: 0.903
- F1-score: 0.928

**Analysis**
Reducing the number of features leads to a deterioration across all evaluation metrics. This indicates that a vocabulary size of 2500 is insufficient and prevents the model from generalizing effectively. 

![](images/I-2-1.jpeg)
![](images/I-2-2.jpeg)

---

## II. SMS-Only Strategy (`train_eval_sms`)

This strategy evaluates performance when the model is trained and tested only on SMS data.

### II.1 Standard Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 5000  
- Iterations: 10000  

**Results**
- Accuracy: 0.981 
- Precision: 0.978
- Recall: 0.886  
- F1-score: 0.93 

**Analysis**

The model performs very well on SMS data, with extremely high precision. This shows that spam patterns in SMS messages are well captured. However, recall is lower compared to precision, meaning some spam messages are not detected.

![](images/II-1-1.jpeg)
![](images/II-1-2.jpeg)

---

### II.2 Increased Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 10000  
- Iterations: 10000  

**Results**
- Accuracy: 0.981
- Precision: 0.978 
- Recall: 0.886  
- F1-score: 0.930

**Analysis**

Increasing the number of features does not improve performance. The metrics remain unchanged, indicating that the additional features do not add useful information. This confirms that a moderate feature size is sufficient for SMS spam detection.

![](images/II-2-1.jpeg)
![](images/II-2-2.jpeg)
---

## III. Email-Only Strategy (`train_eval_email`)

This strategy focuses exclusively on email messages.

### III.1 Standard Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 5000  
- Iterations: 10000  

**Results**
- Accuracy: 0.977  
- Precision: 0.960 
- Recall: 0.960
- F1-score: 0.959

**Analysis**

The model shows balanced and strong performance across all metrics. High recall and precision indicate that spam emails are correctly detected while minimizing false positives. This makes the email-only model highly reliable.

![](images/III-1-1.jpeg)
![](images/III-1-2.jpeg)

---

### III.2 Increased Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 10000  
- Iterations: 10000  

**Results**
- Accuracy: 0.978 
- Precision: 0.962
- Recall: 0.962
- F1-score: 0.962  

**Analysis**

A slight improvement is observed when increasing the feature size. However, the gain is marginal and may not justify the additional complexity. This confirms that 5000 features already capture most of the relevant information in email data.

![](images/III-2-1.jpeg)
![](images/III-2-2.jpeg)

---

## IV. Cross-Domain Strategy (`train_sms_eval_email`)

This experiment evaluates generalization by training on SMS data and testing on email data.

### IV.1 Standard Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 5000  
- Iterations: 10000  

**Results**
- Accuracy: 0.417  
- Precision: 0.328  
- Recall: 0.929  
- F1-score: 0.485  

**Analysis**

The model detects most spam emails (very high recall) but produces many false positives, resulting in very low precision and accuracy. This indicates that spam patterns learned from SMS do not transfer well to emails.

![](images/IV-1-1.jpeg)
![](images/IV-1-2.jpeg)

---

### IV.2 Increased Feature Size

**Configuration**
- Model: Logistic Regression  
- Number of features: 10000  
- Iterations: 10000  

**Results**
- Accuracy: 0.415
- Precision: 0.328 
- Recall: 0.928  
- F1-score: 0.484  

**Analysis**

Increasing the feature size does not improve cross-domain performance. The issue is not feature richness but domain mismatch. SMS and email spam use different language structures and patterns.

![](images/IV-2-1.jpeg)
![](images/IV-2-2.jpeg)

---

## V. Influence of Tokenization Pattern (`TOKEN_REGEX`)

This experiment studies how tokenization affects performance using the combined dataset and default parameters.

### V.1 First Token Pattern :
([A-Za-z0-9][A-Za-z0-9]+) : Finds words made of letters and numbers that have at least two characters.

**Results**
- Accuracy: 0.971  
- Precision: 0.965  
- Recall: 0.911  
- F1-score: 0.937  

---
![](images/V-1-1.jpeg)


### V.2 Second Token Pattern:
([a-zA-Z0-9]+|[^\w\s]+): Splits text into tokens by capturing normal words (letters or numbers) and also grouping symbols (like !!, ??, ...) as their own tokens.


**Results**
- Accuracy: 0.974  
- Precision: 0.977  
- Recall: 0.912  
- F1-score: 0.943  

**Analysis**

Changing the tokenization pattern slightly improves all metrics, especially precision and F1-score. This suggests that better token filtering helps the model focus on more meaningful words and reduces noise from irrelevant tokens.

![](images/V-1-2.jpeg)

---

## Business Results and Recommendations

### Key Business Insights

- **Email-specific models** deliver the most balanced and reliable performance, making them well suited for production email filtering.
- **SMS-specific models** achieve very high precision, which is ideal for avoiding false spam alerts in short messages.
- **Cross-domain training** is not effective. Training on SMS data alone does not generalize well to email spam detection.
- **Feature size optimization** shows that more features do not necessarily improve performance. Moderate feature sizes offer the best trade-off.
- **Tokenization choices** have a measurable impact and should be carefully tuned.

### Recommendations

- Deploy **separate models for email and SMS** rather than a single cross-domain model.
- Prefer **5000 features** for most use cases to balance performance and efficiency.
- Use the **second tokenization pattern** as the default configuration.
- Rely on **MLflow tracking** to monitor future experiments and support continuous improvement.
- For business-critical applications, prioritize **precision** to minimize the risk of blocking legitimate messages.

Overall, the results demonstrate that a well-tuned logistic regression model combined with proper NLP preprocessing can provide strong and reliable spam detection performance in real-world scenarios.

## How to Run the Project

This section explains how to install dependencies and run the spam detection pipeline from the command line.

### 1. Install Dependencies

Install the required dependencies using **uv**:

```bash
uv sync
```
This command will create the virtual environment and install all dependencies.

### 2. Run the Pipeline

After installing dependencies, you can run the pipeline using the run_pipeline.py script. The pipeline supports several command-line arguments to customize the model, feature extraction, and data splitting strategy.
```bash
uv run python scripts/run_pipeline.py 
  --model <model_type> 
  --splitting_method <splitting_strategy> 
  --n-features <number_of_features> 
  --n-iterations <number_of_iterations> 
  --log-level <silent|normal|verbose> 
  --mlflow
  ```

### 3. Results and Experiment Tracking

Training progress and evaluation results are displayed directly in the terminal.

When MLflow is enabled, all parameters, metrics, and trained models are stored in the mlruns/ directory.

To explore experiments using the MLflow UI:
```bash
mlflow ui --backend-store-uri ./mlruns
```

## Project Structure

``` text
spam_detection/
├── images/                  
├── notebooks/                  
│   └── spam_detection.ipynb
├── data/                  
│   ├── sms_spam.csv
│   └── email_spam.csv
├── mlruns/                
├── scripts/               
│   ├── run_pipeline.py
│   └── run_tests.py
├── src/                  
│   ├── pipeline/          
│   │   ├── data_processor.py    
│   │   ├── feature_engineer.py  
│   │   ├── model_trainer.py     
│   │   └── evaluator.py        
│   └── utils/             
│       ├── config.py
│       ├── evaluation_utils.py   
│       ├── utils.py
│       └── logger.py
├── tests/                
│   ├── conftest.py
│   ├── test_data_processor.py
│   ├── test_feature_engineer.py
│   ├── test_model_trainer.py
│   └── test_evaluator.py
└── README.md            
```  
## Authors

- **Brahim ONASSER** 
- **Mohamed RHARRASSI** 
- **Saad AGOUMI**
- **Mohamed Ali BOULLOUZ**
- **Hanan ALI**