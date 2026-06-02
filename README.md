# Breast Cancer Diagnostic Classification
Support Vector Machine classifier that distinguishes malignant from benign tumors on the Wisconsin Diagnostic Breast Cancer dataset, with a comparison across three kernels.

# Overview
A diagnostic classification study evaluating how SVM kernel choice affects performance on a 30-feature medical dataset. Emphasis on proper preprocessing (feature scaling) and a fair, stratified comparison of linear, RBF, and polynomial kernels.

# Approach
Preprocessing: StandardScaler fit on training data only, to prevent leakage.
Models: SVC with linear, rbf, and poly kernels (gamma="scale").
Evaluation: stratified 20% test split; per-kernel confusion matrices and weighted F1 comparison.

# Results
High F1 across all kernels (>0.95); RBF and Linear lead the comparison.
Confusion matrices show very few false negatives — the priority in a diagnostic context.

# Tech stack
Python · scikit-learn · pandas · matplotlib

# Run it
pip install scikit-learn pandas matplotlib

python breast_cancer.py

# Repo contents
breast_cancer.py — preprocessing, three-kernel comparison, evaluation

charts/ — confusion matrices and F1 comparison

