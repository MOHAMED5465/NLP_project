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
from sklearn.preprocessing import LabelEncoder
# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline import DataProcessor, FeatureEngineer, ModelTrainer
from pipeline.evaluator import Evaluator
from utils.config import MODEL_TYPES, TARGET_COL ,DEFAULT_PARAM_GRIDS,CITY_COL

from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed
from utils.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
# TODO Import parameter grids for optimization (Workshop 3)

# TODO Import MLflow (Workshop 4)
import mlflow

def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    # TODO Add MLflow setup and run start (Workshop 4)
    if args.mlflow:
        # Configuration MLflow simple
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        # Create descriptive run name
        run_name = f"{args.model}_{'optimized' if args.optimize else 'base'}"
        # Starting the run
        mlflow.start_run(run_name = run_name)
        # Set tags for Dataset and Model columns in MLflow UI
        mlflow.set_tags({
            # Dataset tags (for Dataset column)
            "dataset.source": "airquality_dataset_train_test",
            "dataset.version": "1.0",
            # Model tags (for Model column)
            "model.type": args.model,
            "model.library": "scikit-learn",
            # Pipeline tags
            "pipeline.stage": "production" if args.optimize else "development"
        })
        # Log pipeline configuration parameters
        mlflow.log_params(vars(args))
        logger.info(f"🚀 MLflow Run démarré : {run_name}")
    try:
        # Pipeline header with configuration
        logger.header("AIR QUALITY ML PIPELINE")
        with logger.indent():
            logger.info(f"Model: {args.model}")
            logger.info(f"Features: {args.n_features}")
            logger.info(f"Selection method: {args.method}")
            logger.info(f"Optimization: {'Enabled' if args.optimize else 'Disabled'}")
            logger.info(f"MLflow tracking: {'Enabled' if args.mlflow else 'Disabled'}")
        if args.mlflow:
                logger.info("Final model will be retrained on all data and registered in MLflow")

        # Initialize components
        processor = DataProcessor()
        engineer = FeatureEngineer()
        trainer = ModelTrainer()

        # Step 1: Data Loading and Preprocessing
        logger.step("Data Loading and Preprocessing", 1)
        with logger.timer("Data loading and preprocessing"):
            train_data, test_data = processor.load_and_preprocess(imputation_method=args.imputation_method)

        # TODO Add MLflow dataset logging (Workshop 4)
        if args.mlflow:
            # Log dataset inline (no separate function)
            dataset = mlflow.data.from_pandas(train_data, name="training_data")
            mlflow.log_input(dataset, context="training")
            # Log dataset metrics
            mlflow.log_metrics({
                "dataset_n_samples_train": len(train_data),
                "dataset_n_samples_test": len(test_data),
                "dataset_n_features_raw": train_data.shape[1]
            })    

        # Step 2: Feature Engineering
        logger.step("Feature Engineering", 2)
        with logger.timer("Feature engineering"):
            train_features, test_features = engineer.extract_all_features(train_data, test_data)

        with logger.indent():
            logger.data_info(f"Original features: {train_data.shape[1]}")
            logger.feature_info(f"Features after engineering: {train_features.shape[1]}")

        # Step 3: Feature Selection
        logger.step("Feature Selection", 3)
        with logger.timer("Feature selection"):
            selected_features = engineer.select_best_features(
                train_features, 
                method=args.method, 
                n_features=args.n_features
            )

        logger.feature_info(f"Selected {len(selected_features)} features")

        # TODO Add MLflow feature selection logging (Workshop 4)
        if args.mlflow:
            # Note: engineer.select_best_features() already logs MLflow parameters
            # We just log additional pipeline-specific info with different parameter names
            mlflow.log_metric("selected_n_features", len(selected_features))

        # Step 4: Cross-Validation Evaluation
        logger.step("Cross-Validation Evaluation", 4)

        # Initialize evaluator
        evaluator = Evaluator()

        # TODO Create model for cross-validation
        cv_model = trainer.create_model(model_type = args.model)
        # TODO Prepare data X, y, and groups for cross-validation

        X = train_features[selected_features]
        y = train_data[TARGET_COL]
        groups=train_features[CITY_COL]
        if not args.optimize:
            with logger.timer("Cross-validation"):
                # TODO Standard cross-validation using Evaluator
                cv_results = evaluator.cross_validate_model(cv_model, X, y, groups)
        # TODO Add hyperparameter optimization logic (Workshop 3)
        else:
            # Get parameter grid for the model
            param_grid=DEFAULT_PARAM_GRIDS.get(args.model, {})
            # If no grid is defined, use default parameters
            if not param_grid:
                 with logger.timer("Cross-validation"):
                    cv_results = evaluator.cross_validate_model(cv_model, X, y, groups)
            # If grid is defined, perform optimization
            else:      
                # Perform hyperparameter optimization
                try:
                    with logger.timer("Hyperparmeter Optimisation"):
                    # Use optimized model for final evaluation
                    # Quick evaluation to get full cv_results format
                        optimisation_results=evaluator.hyperparameter_optimization_cv(cv_model, param_grid, X, y,groups)
                        cv_model = optimisation_results[0]
                        cv_results=evaluator.cross_validate_model(cv_model, X, y,groups)
                    # Add MLflow hyperparameter optimization logging (Workshop 4)
                        if args.mlflow:
                            mlflow.log_metrics({
                                "best_score_rmse": optimisation_results[2]
                            })
                            mlflow.log_params(
                                optimisation_results[1])
                except Exception as e:
                    print(f"\n❌ Optimization failed: {e}")
                    with logger.timer("Cross-validation"):
                        cv_results = evaluator.cross_validate_model(cv_model, X, y,groups)

        # Extract results for compatibility
        mean_rmse = cv_results['rmse_mean']
        std_rmse = cv_results['rmse_std']
        mean_r2 = cv_results['r2_mean']
        std_r2 = cv_results['r2_std']

        # TODO Add MLflow model and results logging (Workshop 4)
        if args.mlflow:
            # Log cross-validation results
            mlflow.log_metrics({
                "final_cv_rmse_mean": mean_rmse,
                "final_cv_rmse_std": std_rmse,
                "final_cv_r2_mean": mean_r2,
                "final_cv_r2_std": std_r2
            })
            # Log the trained model (for Model column)
            if not args.optimize:
                    input_sample = X.head(5).copy()
                    # Step 1: Prepare clean data for MLflow (avoid warnings)
                    # Remove rows with missing values and convert to float64
                    input_sample = input_sample.dropna()
                    try:
                        input_sample = input_sample.astype(float)
                    except ValueError:
                        pass    
                    # Step 2: Create MLflow model signature using clean data
                    # The signature describes input/output format for the model
                    from mlflow.models.signature import  infer_signature
                    prediction_sample = cv_model.predict(input_sample)
                    signature = infer_signature(input_sample, prediction_sample)
                    # Step 3: Create descriptive model name (appears in Model column)
                    cv_model_name = f"{args.model}_base_cv_trained_fold_4"
                    # Step 4: Prepare input example for MLflow documentation
                    # This shows users what kind of data the model expects
                    # Log model to MLflow
                    # Register model in MLflow Model Registry
                    mlflow.sklearn.log_model(
                        sk_model=cv_model,
                        artifact_path="intermediate_models_fold_4",
                        signature=signature,
                        input_example=input_sample,  
                        registered_model_name=cv_model_name
                    )
                            
                

        # TODO Step 5: Save Model (Workshop 4)
        if args.mlflow:    
            logger.step("Saving the final model", 5)
            # Case 1:  when the cv_model is the optimized model, it is already trained on all the training data
            if args.optimize:
                logger.info("✅ Optimized model detected: using best_estimator_ directly.")
            else :
                logger.info("🔄 Non-optimized model: Retraining on full Training Set...")
                # Retrain final model on all training data (best practice)
                cv_model.fit(X,y)
                logger.info("✅ Retraining completed.")
        # Log the final model to MLflow
            # Prepare clean data for MLflow model signature
            input_sample = X.head(5).copy().dropna()
            try:
                input_sample = input_sample.astype(float)
            except ValueError:
                pass
            # Create the signature
            from mlflow.models.signature import infer_signature
            predicted_sample = cv_model.predict(input_sample)
            signature = infer_signature(input_sample, predicted_sample)
            # Create model name for MLflow
            model_name = f"{args.model}_{'optimized' if args.optimize else 'base'}_final_model"
            # Log final model to MLflow
            # Register model in MLflow Model Registry
            mlflow.sklearn.log_model(
                sk_model = cv_model,
                artifact_path="final_models",
                signature = signature,
                input_example=input_sample,
                registered_model_name=model_name
            )
                
            
        # Prepare results for summary
        model_name = args.model
        cv_results_dict = {
            'rmse_mean': mean_rmse,
            'rmse_std': std_rmse,
            'r2_mean': mean_r2,
            'r2_std': std_r2
        }

        results = {
            'model_type': args.model,
            'cv_results': cv_results_dict,
            'selected_features': selected_features
        }

        # Step 6: Results Summary
        logger.step("Results Summary", 6)
        end_time = time.time()
        execution_time = format_time_elapsed(start_time, end_time)
        summary = {
            'Model': model_name,
            'RMSE': f"{cv_results_dict.get('rmse_mean', 'N/A'):.3f}",
            'R²': f"{cv_results_dict.get('r2_mean', 'N/A'):.3f}",
            'Features': len(selected_features),
            'Selection Method': args.method,
            'Optimized': args.optimize,
            'Execution Time': execution_time
        }
        logger.results_summary(summary)
        # TODO Add MLflow final results logging (Workshop 4)
        if args.mlflow:
            mlflow.log_params(summary)
        logger.pipeline_complete(end_time - start_time)
        return {
            'results': results,
            'summary': summary,
            'selected_features': selected_features,
            'execution_time': execution_time
        }
    # TODO End MLflow run (Workshop 4)
    except Exception as e:
        raise e
    finally:
        # TODO End MLflow run (Workshop 4)
        if args.mlflow:
            mlflow.end_run()

def parse_arguments():
    """Parse command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Run Air Quality ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model', type=str, default='linear',
        choices=MODEL_TYPES,
        help='Model type to train'
    )
    
    parser.add_argument(
        '--n-features', type=int, default=15,
        help='Number of features to select'
    )
    
    parser.add_argument(
        '--method', type=str, default='selectkbest',
        choices=['selectkbest', 'rfe'],
        help='Feature selection method'
    )
    
    parser.add_argument(
        '--optimize', action='store_true',
        help='Enable hyperparameter optimization using GridSearchCV'
    )
    
    parser.add_argument(
        '--compare', action='store_true',
        help='Compare multiple models instead of training single model'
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

    # TODO Add MLflow tracking argument --mlflow (Workshop 4)
    parser.add_argument(
        '--mlflow', action='store_true',
        help='Enable mlflow tracking'
    )
    # Adding imputation_method argument
    parser.add_argument(
        '--imputation_method', type=str, default='fbfill',
        choices=['fbfill', 'hybrid'],
        help='Data imputation method'
    )
    parser.add_argument(
        '--splitting_method', type=str, default="train_eval_combined",
        choices=["train_eval_combined", "train_sms_eval_email", "train_eval_email", "train_eval_sms"],
        help='Splitting method'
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
