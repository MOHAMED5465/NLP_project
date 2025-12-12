"""
Detailed evaluation utilities for Spam Detection.

This module contains evaluation functions with visualizations and detailed analysis
used specifically for the Spam Detection workshop.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

def evaluate_model_detailed(model, X, y, vectorizer=None, model_name="Model"):
    """
    Perform detailed evaluation with visualizations for Spam Detection.
    
    Args:
        model: Trained classifier (e.g., LogisticRegression)
        X: Feature matrix (Vectorized data)
        y: Target variable (True labels)
        vectorizer: (Optional) The fitted CountVectorizer to analyze word importance
        model_name: Name for plots and reports
        
    Returns:
        Dictionary with detailed evaluation results
    """
    print(f"Detailed evaluation of {model_name}...")
    
    # 1. Make predictions
    y_pred = model.predict(X)
    # Get probabilities for ROC curve if supported
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
    
    # 2. Calculate metrics (Using the notebook's logic wrapped here)
    from pipeline import Evaluator
    
    metrics = Evaluator.calculate_metrics(y, y_pred)
    
    print("-" * 30)
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print("-" * 30)
    
    # 3. Create visualizations
    _create_evaluation_plots(y, y_pred, y_prob, model_name)
    
    # 4. Feature Importance Analysis (Specific to NLP/Spam)
    feature_analysis = {}
    if vectorizer is not None and hasattr(model, 'coef_'):
        feature_analysis = _plot_feature_importance(model, vectorizer, top_n=15)
    
    return {
        'metrics': metrics,
        'predictions': y_pred,
        'feature_analysis': feature_analysis
    }


def _create_evaluation_plots(y_true, y_pred, y_prob, model_name):
    """Create comprehensive evaluation plots for classification."""
    
    # Setup plot grid
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'{model_name} - Evaluation Results', fontsize=16, fontweight='bold')
    
    # --- Plot 1: Confusion Matrix ---
    ax1 = axes[0]
    cm = confusion_matrix(y_true, y_pred)
    
    # Create labels
    group_names = ['True Neg (Ham)', 'False Pos', 'False Neg', 'True Pos (Spam)']
    group_counts = ['{0:0.0f}'.format(value) for value in cm.flatten()]
    group_percentages = ['{0:.2%}'.format(value) for value in cm.flatten()/np.sum(cm)]
    
    labels = [f'{v1}\n{v2}\n{v3}' for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
    labels = np.asarray(labels).reshape(2,2)
    
    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', ax=ax1, cbar=False)
    ax1.set_xlabel('Predicted Label')
    ax1.set_ylabel('True Label')
    ax1.set_title('Confusion Matrix')
    
    # --- Plot 2: ROC Curve (if probabilities available) ---
    ax2 = axes[1]
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('Receiver Operating Characteristic (ROC)')
        ax2.legend(loc="lower right")
    else:
        ax2.text(0.5, 0.5, 'Probabilities not available\nfor ROC Curve', 
                 ha='center', va='center')
        ax2.axis('off')

    plt.tight_layout()
    plt.show()


def _plot_feature_importance(model, vectorizer, top_n=1000):
    """
    Analyze and plot the most important words for Spam detection.
    (Equivalent to "Air Quality specific analysis" but for NLP)
    """
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    
    # Sort coefficients
    top_positive_indices = np.argsort(coefs)[-top_n:] # Strongest Spam indicators
    top_negative_indices = np.argsort(coefs)[:top_n]  # Strongest Ham indicators
    
    top_spam_words = [(feature_names[i], coefs[i]) for i in top_positive_indices]
    top_ham_words = [(feature_names[i], coefs[i]) for i in top_negative_indices]
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot Spam Words
    spam_words, spam_scores = zip(*top_spam_words)
    axes[1].barh(range(top_n), spam_scores, align='center', color='salmon')
    axes[1].set_yticks(range(top_n))
    axes[1].set_yticklabels(spam_words)
    axes[1].set_title(f"Top {top_n} Words Indicating SPAM")
    axes[1].set_xlabel("Coefficient Strength")
    
    # Plot Ham Words
    ham_words, ham_scores = zip(*top_ham_words)
    axes[0].barh(range(top_n), ham_scores, align='center', color='lightgreen')
    axes[0].set_yticks(range(top_n))
    axes[0].set_yticklabels(ham_words)
    axes[0].set_title(f"Top {top_n} Words Indicating HAM (Safe)")
    axes[0].set_xlabel("Coefficient Strength") # Negative values
    
    plt.tight_layout()
    plt.show()
    
    return {
        'top_spam': top_spam_words,
        'top_ham': top_ham_words
    }