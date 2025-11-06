
What I implemented

Updated task3.py to:
Load TASK3/loan_data.csv if present, otherwise generate a realistic synthetic dataset and save it as loan_data_synthetic.csv.
Perform EDA: head, info, missing values with percentages, target balance, numeric summaries.
Save EDA plots: loan status distribution, applicant income distribution, numeric correlations.
Preprocess: impute missing values (if any), one-hot encode categorical variables, label-encode target, scale numeric features.
Train two baseline models: LogisticRegression and RandomForestClassifier.
Evaluate both models: accuracy, precision, recall, F1, ROC-AUC, and print confusion matrix + classification report.
Save ROC curve, best-model confusion matrix, RandomForest feature importances.
Save trained models and scaler to TASK3_outputs, and a small report.csv.
Files created

loan_data_synthetic.csv (synthetic dataset, created because no real CSV was present)
loan_status_distribution.png
applicant_income_dist.png
numeric_correlations.png
roc_curves.png
RandomForest_confusion_matrix.png (or LogisticRegression_confusion_matrix.png depending on best AUC)
rf_feature_importances.png
logistic_model.joblib
randomforest_model.joblib
scaler.joblib
report.csv
Run results (from this session)

Dataset: 5000 synthetic samples, Loan Status distribution ~ N:69.8% / Y:30.2%
Logistic Regression:
Accuracy: 0.7190
Precision: 0.5644
Recall: 0.3046
F1: 0.3957
ROC-AUC: 0.7245
Random Forest:
Accuracy: 0.7400
Precision: 0.6029
Recall: 0.4073
F1: 0.4862
ROC-AUC: 0.7509
Notes and next steps

RandomForest performed better than Logistic Regression here (higher ROC-AUC and F1) — expected for a nonlinear synthetic dataset.
If you have a real loan_data.csv, place it in TASK3 and re-run task3.py — the script will load it instead of the synthetic file and run the full pipeline.
Next improvements I can make on request:
Hyperparameter tuning (GridSearchCV) for RandomForest (and logistic regularization).
Address class imbalance with SMOTE or class weights.
Add SHAP or permutation importance for deeper model explainability.
Export a Jupyter notebook that walks through EDA, modeling, and findings interactively.
If you'd like, I can now:

Run hyperparameter tuning (GridSearchCV) on the RandomForest.
Add SMOTE and show its effect.
Prepare a short PDF/README summarizing findings.