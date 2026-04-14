# Logistic Regression Binary Classification: Breast Cancer Detection

## 1. Problem Statement
The objective of this project is to build a robust, production-quality binary classification system to diagnose breast cancer tumors as either Malignant (cancerous) or Benign (non-cancerous) based on cell nucleus attributes. In medical diagnostics, **False Negatives** (failing to detect cancer) are highly dangerous. Therefore, the system must balance overall accuracy with the critical business need to maximize **Recall (Sensitivity)**.

## 2. Dataset Description
This project uses a Breast Cancer diagnostics dataset containing **569 instances** and **32 features**, plus an ID and Diagnosis column. The continuous features describe characteristics of the cell nuclei present in images of fine needle aspirate (FNA) of a breast mass, including mean, standard error, and "worst" (largest mean value) measurements for traits like:
- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness

**Target Variable**:
- `diagnosis`: 'M' = Malignant (Encoded as `1`), 'B' = Benign (Encoded as `0`).

## 3. Approach

Our methodology follows a rigorous, audit-ready ML workflow:

### A. Exploratory Data Analysis (EDA)
- Validated the shape of the dataset and ensured class proportions were understood (~62.7% Benign, ~37.3% Malignant).

### B. Preprocessing
- **Data Cleansing**: Dropped non-predictive columns (`id` and a trailing null column `Unnamed: 32` caused by CSV format).
- **Target Encoding**: Mapped string targets to binary integer flags `(0, 1)`.
- **Validation**: Asserted that 0 nulls remained and all features were successfully cast to numeric matrices.
- **Train/Test Split**: Performed a stratified 80/20 split to maintain class balance in both partitions.
- **Feature Scaling**: Fit a `StandardScaler` on the training set only (preventing data leakage), and applied the transformation to both sets.

### C. Model Development
- Trained a `LogisticRegression` algorithm.
- Set `solver='lbfgs'` and `class_weight='balanced'` to explicitly handle the minor class imbalance.
- `random_state=42` is set to guarantee deterministic and reproducible behavior.

### D. Threshold Optimization
- By default, Logistic Regression uses a probability threshold of `0.5`. 
- To prioritize detecting true cases of malignancy (Recall), we computed the Precision-Recall curve to locate the point where Recall is near 100%, and mapped this to a revised threshold.

## 4. Results & Evaluation

**Default Threshold (0.50)**:
- **ROC-AUC Score**: `0.9954`
- **Precision**: `0.9756`
- **Recall**: `0.9524`
- **F1 Score**: `0.9639`

**Optimized Threshold (0.0882)**:
- **Precision**: `0.8235`
- **Recall**: `1.0000`
- **F1 Score**: `0.9032`

### Interpretation
By lowering the decision threshold from `0.5` to `0.08`, the model becomes highly cautious, flagging more instances as potentially malignant. 
- **Business Implication**: We achieve 100% Recall, meaning virtually 0 malignant tumors pass undetected (zero False Negatives). This comes at the expense of a lower Precision (82%), meaning there will be some False Positives (benign tumors flagged for further biopsies). In healthcare, this trade-off is often ideal.

## 5. Mathematical Explainability

**1. The Sigmoid Function:**
A standard linear regression model computes a linear combination of features ($Z = \beta_0 + \beta_1X_1 + \dots$), outputting a continuous real number. Logistic regression passes this $Z$ through a Sigmoid (Logistic) Function:
$$ S(Z) = \frac{1}{1 + e^{-Z}} $$
This S-shaped curve perfectly squashes the unbounded output into a clean probability range between `0.0` and `1.0`.

**2. Decision Rule:**
The output generated is a probability: $P(Y=1 | X)$. 
To establish a rigid class mapping, a **threshold** is introduced.
- If $P \geq threshold$, the instance is classed as `1` (Malignant).
- If $P < threshold$, the instance is classed as `0` (Benign).

## 6. How to Run

**Prerequisites**: Python 3.9+ with standard ML libraries.

1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the pipeline:
   ```bash
   python main.py
   ```
3. The script will print the metrics to the console and cleanly export three visualizations to the active directory:
   - `images/roc_curve.png`
   - `images/confusion_matrix_before_after.png`
   - `images/feature_importance.png`

## 7. Future Improvements
- **Cross Validation**: Implement K-Fold Stratified Cross Validation to get a much tighter and un-biased confidence bound on performance metrics.
- **L1 / L2 Regularization Grid Search**: Apply a hyperparameter tuning framework like `GridSearchCV` to locate optimal `C` penalties.
- **Correlated Feature Dropping**: Highly correlated attributes (like cell Area vs. Radius) can artificially inflate variances; implementing a correlation-filter pipeline could add further robustness.
