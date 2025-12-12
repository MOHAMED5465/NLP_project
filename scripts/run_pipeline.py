#!/usr/bin/env python3
"""
Simple Air Quality ML Pipeline with Inline MLflow Integration

This pipeline includes MLflow logging directly in the main workflow without
utility functions, making it easy for students to understand.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import os
# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline import DataProcessor, FeatureEngineer, ModelTrainer, Evaluator
from utils.config import MODEL_TYPES, TARGET_COL ,MESSAGE_COL, TOKEN_REGEX, NB_FEATURES
from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed
from utils.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, NB_ITERATIONS

# Import MLflow 
import mlflow
from mlflow.models.signature import  infer_signature
def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    # TODO Add MLflow setup and run start 
    if args.mlflow:
        # Configuration MLflow simple
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        # Create descriptive run name
        run_name = f"{args.model}"
        # Starting the run
        mlflow.start_run(run_name = run_name)
        # Set tags for Dataset and Model columns in MLflow UI
        mlflow.set_tags({
            # Dataset tags (for Dataset column)
            "dataset.source": "spam_detection_dataset_sms_email",
            "dataset.version": "1.0",
            # Model tags (for Model column)
            "model.type": args.model,
            "model.library": "scikit-learn",
            # Pipeline tags
            "pipeline.stage": "production"
        })
        # Log pipeline configuration parameters
        mlflow.log_params(vars(args))
        logger.info(f"🚀 MLflow Run démarré : {run_name}")
    try:
        # Pipeline header with configuration
        logger.header("SPAM DETECTION ML PIPELINE")
        with logger.indent():
            logger.info(f"Model: {args.model}")
            logger.info(f"Features: {args.n_features}")
            logger.info(f"Splitting method: {args.splitting_method}")
            logger.info(f"MLflow tracking: {'Enabled' if args.mlflow else 'Disabled'}")
        if args.mlflow:
                logger.info("Final model will be retrained on all data and registered in MLflow")

        # Initialize components
        processor = DataProcessor()
        engineer = FeatureEngineer()
        trainer = ModelTrainer()
        evaluator = Evaluator()

        # Data Loading and Preprocessing
        logger.step("Data Loading and Preprocessing", 1)
        with logger.timer("Data loading and preprocessing"):
            training_messages, testing_messages, training_labels, testing_labels = processor.load_data(splitting_method = args.splitting_method)
        # TODO Add MLflow dataset logging (Workshop 4)
        if args.mlflow:
            # Log dataset inline (no separate function)
            dataset = mlflow.data.from_pandas(training_messages, name="training_messages")
            mlflow.log_input(dataset, context="training")
            # Log splitting method
            mlflow.log_params({
                "splitting_method": args.splitting_method
            })
            # Log dataset metrics
            mlflow.log_metrics({
                "dataset_n_samples_train": len(training_messages),
                "dataset_n_samples_test": len(testing_messages),
                "dataset_n_features": training_messages.shape[1]
            })    

        #  Feature Engineering
        logger.step("Feature Extraction", 2)
        with logger.timer("Feature engineering"):
            train_features, test_features = engineer.extract_features(training_messages, testing_messages,args.n_features,args.token_pattern)
        with logger.indent():
            logger.data_info("Original features: 1 (Raw Text)")
            logger.feature_info(f"Features after engineering: {train_features.shape[1]}")

        model = trainer.train_single_model(train_features, training_labels, max_iter=args.n_iterations , model_type = args.model)
        # Making predictions
        y_pred = trainer.predict(model, test_features)
        # Evaluating the model 
        metrics  = evaluator.calculate_metrics(testing_labels, y_pred)
        # Extract results for compatibility
        acc = metrics['accuracy']
        prec = metrics['precision']
        rec = metrics['recall']
        f1 = metrics['f1']
        # Add MLflow model and results logging
        if args.mlflow:
            # Log cross-validation results
            mlflow.log_metrics({
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1
            })
        # Save Model
        if args.mlflow:    
        # Log the final model to MLflow
            # Prepare clean data for MLflow model signature
            input_sample = train_features.head(5).copy().dropna()
            try:
                input_sample = input_sample.astype(float)
            except ValueError:
                pass
            # Create the signature
            predicted_sample = model.predict(input_sample)
            signature = infer_signature(input_sample, predicted_sample)
            # Create model name for MLflow
            model_name = f"{args.model}_final_model"
            # Log final model to MLflow
            # Register model in MLflow Model Registry
            mlflow.sklearn.log_model(
                sk_model = model,
                artifact_path="final_models",
                signature = signature,
                input_example=input_sample,
                registered_model_name=model_name
            )
            
        # Prepare results for summary
        model_name = args.model
        results = {
            'model_type': args.model,
            'results': metrics,
            'number of selected features': args.n_features
        }
        # Results Summary
        logger.step("Results Summary", 3)
        end_time = time.time()
        execution_time = format_time_elapsed(start_time, end_time)
        summary = {
            'Model': model_name,
            'Accuracy': f"{metrics.get('accuracy', 'N/A'):.3f}",
            'Precision': f"{metrics.get('precision', 'N/A'):.3f}",
            'Recall': f"{metrics.get('recall', 'N/A'):.3f}",
            'f1 score': f"{metrics.get('f1', 'N/A'):.3f}",
            'Number of features': train_features.shape[1],
            'Splitting Method': args.splitting_method,
            'Execution Time': execution_time
        }
        logger.results_summary(summary)
        # Add MLflow final results logging 
        if args.mlflow:
            mlflow.log_params(summary)
        logger.pipeline_complete(end_time - start_time)
        return {
            'results': results,
            'summary': summary,
            'Number_features': train_features.shape[1],
            'execution_time': execution_time
        }
    # End MLflow run 
    except Exception as e:
        raise e
    finally:
        # TODO End MLflow run 
        if args.mlflow:
            mlflow.end_run()

def parse_arguments():
    """Parse command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Run Spam detection pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model', type=str, default='logistic_regression',
        choices=MODEL_TYPES,
        help='Model type to train'
    )
    
    parser.add_argument(
        '--n-features', type=int, default=NB_FEATURES,
        help='Number of features to select'
    )
    parser.add_argument(
        '--n-iterations', type=int, default=NB_ITERATIONS,
        help='Number of iterations'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose output (deprecated, use --log-level verbose)'
    )
    
    parser.add_argument(
        '--log-level', type=str, default='normal',
        choices=['silent', 'normal', 'verbose'],
        help='Logging level: silent (no output), normal (main steps), verbose (all details)'
    )

    # Add MLflow tracking argument --mlflow
    parser.add_argument(
        '--mlflow', action='store_true',
        help='Enable mlflow tracking'
    )
    parser.add_argument(
        '--splitting_method', type=str, default="train_eval_combined",
        choices=["train_eval_combined", "train_sms_eval_email", "train_eval_email", "train_eval_sms"],
        help='Splitting method'
    )
    parser.add_argument(
        '--token_pattern', type=str, default=TOKEN_REGEX,
        help='Tokenisation pattern'
    )

    return parser.parse_args()

def main():
    """Main entry point."""
    
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Configure logging level
        if args.verbose:
            # Support legacy --verbose flag
            log_level = LogLevel.VERBOSE
        else:
            log_level = log_level_from_string(args.log_level)
        
        set_log_level(log_level)
        
        # Run pipeline
        run_pipeline(args)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
