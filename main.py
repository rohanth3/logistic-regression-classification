"""
Logistic Regression Binary Classification Pipeline
This script trains a Logistic Regression model on the Breast Cancer dataset.
It handles preprocessing, modeling, evaluation, threshold tuning, and visualization.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score, 
    roc_curve,
    precision_recall_curve
)

def load_and_preprocess_data(filepath='data/data.csv'):
    """
    Loads data, drops unnecessary columns, encodes target variable,
    and returns features (X) and target (y).
    """
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: {filepath} not found.")
        return None, None
    
    print("\n--- Step 1: Data Exploration (EDA) ---")
    print(f"Dataset Shape: {df.shape}")
    print("\nClass Distribution:")
    print(df['diagnosis'].value_counts(normalize=True).round(3))
    
    print("\n--- Step 2: Preprocessing ---")
    # Drop 'id' and 'Unnamed: 32' which is often parsed as all NaNs due to trailing commas
    cols_to_drop = ['id']
    if 'Unnamed: 32' in df.columns:
        cols_to_drop.append('Unnamed: 32')
        
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Encode Target: Malignant (M) -> 1, Benign (B) -> 0
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    # Data Validation Checks
    assert df.isnull().sum().sum() == 0, "Error: Missing values found in the dataset!"
    print("Null check passed: 0 missing values.")
    assert df.dtypes.apply(lambda x: pd.api.types.is_numeric_dtype(x)).all(), "Error: Non-numeric columns found!"
    print("Data type check passed: All features are numeric.")
    
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']
    
    return X, y

def train_and_visualize():
    """
    Executes the entire Machine Learning pipeline.
    """
    X, y = load_and_preprocess_data()
    if X is None:
        return
    
    # Train-test split (stratified keeps class proportions consistent)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Feature Scaling (Fit on Train, Transform Train & Test to prevent data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n--- Step 3: Model Development ---")
    # We use liblinear or lbfgs; standard lbfgs handles the dataset well. Handle imbalance using class_weight
    model = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    # Predict absolute classes and probabilities
    y_probs = model.predict_proba(X_test_scaled)[:, 1]
    y_pred_default = model.predict(X_test_scaled)
    
    print("\n--- Evaluation Framework (Default Threshold 0.5) ---")
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_probs):.4f}")
    print(f"Precision:     {precision_score(y_test, y_pred_default):.4f}")
    print(f"Recall:        {recall_score(y_test, y_pred_default):.4f}")
    print(f"F1 Score:      {f1_score(y_test, y_pred_default):.4f}")
    
    print("\n--- Threshold Optimization (Critical Requirement) ---")
    
    # Medical diagnostics prioritize Recall (minimizing False Negatives). 
    # We plot the precision-recall curve, then select a threshold prioritizing high Recall.
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
    
    # Goal: Achieve nearly ~98% recall
    target_recall = 0.98
    idx = np.where(recalls >= target_recall)[0][-1]  # Last index where recall >= 0.98
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else 0.5
    
    print(f"Goal: Increase Recall to catch malignant tumors.")
    print(f"Optimal Threshold Selected: {optimal_threshold:.4f}")
    
    # Re-evaluate with the new threshold
    y_pred_optimized = (y_probs >= optimal_threshold).astype(int)
    
    print(f"Precision (Optimized): {precision_score(y_test, y_pred_optimized):.4f}")
    print(f"Recall (Optimized):    {recall_score(y_test, y_pred_optimized):.4f}")
    print(f"F1 Score (Optimized):  {f1_score(y_test, y_pred_optimized):.4f}")
    
    print("\nBusiness Implication:")
    print("By adjusting the threshold downwards, the model is more conservative in declaring 'benign'.")
    print("This increases Sensitivity (Recall), catching more malignant tumors (lower false negatives),")
    print("while tolerating somewhat lower Precision (more false positives / biopsies).")

    print("\n--- Mathematical Explainability ---")
    print("1. Sigmoid Function: Logistic Regression outputs unbounded log-odds ranging from -inf to +inf.")
    print("   The Sigmoid function, S(x) = 1 / (1 + e^-x), maps this output into a valid probability (range 0 to 1),")
    print("   producing an S-shaped curve.")
    print("2. Decision Rule: To convert probabilities to discrete classes, a threshold is applied (default 0.5).")
    print("   If P(y=1 | X) >= threshold, classify as 1 (Malignant); else classify as 0 (Benign).")
    
    print("\n--- Saving Visualizations ---")
    os.makedirs('images', exist_ok=True)
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_score(y_test, y_probs):.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig('images/roc_curve.png')
    plt.close()
    
    # 2. Confusion Matrices Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cm_default = confusion_matrix(y_test, y_pred_default)
    cm_optimized = confusion_matrix(y_test, y_pred_optimized)
    
    sns.heatmap(cm_default, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False)
    axes[0].set_title('Confusion Matrix (Threshold = 0.50)')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    axes[0].set_xticklabels(['Benign', 'Malignant'])
    axes[0].set_yticklabels(['Benign', 'Malignant'])
    
    sns.heatmap(cm_optimized, annot=True, fmt='d', cmap='Oranges', ax=axes[1], cbar=False)
    axes[1].set_title(f'Confusion Matrix (Threshold = {optimal_threshold:.2f})')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    axes[1].set_xticklabels(['Benign', 'Malignant'])
    axes[1].set_yticklabels(['Benign', 'Malignant'])
    
    plt.tight_layout()
    plt.savefig('images/confusion_matrix_before_after.png')
    plt.close()

    # 3. Feature Importances
    coeffs = pd.Series(model.coef_[0], index=X.columns)
    coeffs_sorted = coeffs.sort_values()
    
    plt.figure(figsize=(10, 8))
    coeffs_sorted.plot(kind='barh', color='teal')
    plt.title('Feature Importances (Logistic Regression Coefficients)')
    plt.xlabel('Coefficient Value')
    plt.tight_layout()
    plt.savefig('images/feature_importance.png')
    plt.close()
    
    print("Visualizations saved: 'images/roc_curve.png', 'images/confusion_matrix_before_after.png', 'images/feature_importance.png'")
    print("Pipeline execution complete!")

if __name__ == '__main__':
    train_and_visualize()
