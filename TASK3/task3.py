import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
import joblib
from sklearn.datasets import make_classification

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUTPUT_DIR = os.path.join(OUT_DIR, 'TASK3_outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_synthetic_loan_data(n_samples=5000, random_state=42):
    """Generate a realistic synthetic loan dataset."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_clusters_per_class=2,
        weights=[0.7, 0.3],
        flip_y=0.01,
        random_state=random_state,
    )
    df = pd.DataFrame(X, columns=[
        'applicant_income_scaled', 'coapplicant_income_scaled', 'loan_amount_scaled',
        'loan_term_scaled', 'credit_history_score', 'dependents_score', 'age_score', 'population_score'
    ])

    # Map scaled features to realistic ranges
    rng = np.random.default_rng(random_state)
    df['ApplicantIncome'] = (np.abs(df['applicant_income_scaled']) * 5000 + 2000).round().astype(int)
    df['CoapplicantIncome'] = (np.abs(df['coapplicant_income_scaled']) * 2000).round().astype(int)
    df['LoanAmount'] = (np.abs(df['loan_amount_scaled']) * 150 + 50).round().astype(int)
    df['Loan_Amount_Term'] = np.where(np.abs(df['loan_term_scaled']) < 1.0, 360, 120)
    df['Credit_History'] = (df['credit_history_score'] > 0).astype(int)
    df['Dependents'] = np.select([
        df['dependents_score'] < -0.5,
        df['dependents_score'].between(-0.5, 0.5),
        df['dependents_score'] > 0.5
    ], [0, 1, 2])
    df['Gender'] = rng.choice(['Male', 'Female'], size=n_samples, p=[0.6, 0.4])
    df['Married'] = rng.choice(['Yes', 'No'], size=n_samples, p=[0.7, 0.3])
    df['Education'] = rng.choice(['Graduate', 'Not Graduate'], size=n_samples, p=[0.8, 0.2])
    df['Self_Employed'] = rng.choice(['Yes', 'No'], size=n_samples, p=[0.12, 0.88])
    df['Property_Area'] = rng.choice(['Urban', 'Rural', 'Semiurban'], size=n_samples, p=[0.3, 0.3, 0.4])

    # Target: use provided y but with some business logic
    df['Loan_Status'] = np.where(y == 1, 'Y', 'N')

    # Keep only relevant columns
    out = df[[
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
        'Credit_History', 'Property_Area', 'Loan_Status'
    ]].copy()
    return out


def load_or_generate(path=os.path.join(os.path.dirname(__file__), 'loan_data.csv')):
    if os.path.exists(path):
        df = pd.read_csv(path)
        source = path
    else:
        df = generate_synthetic_loan_data()
        path_out = os.path.join(os.path.dirname(__file__), 'loan_data_synthetic.csv')
        df.to_csv(path_out, index=False)
        source = path_out
    return df, source


def main():
    sns.set_style('whitegrid')
    print('Loading dataset (real if present, otherwise synthetic)...')
    df, source = load_or_generate()
    print(f'Dataset loaded from: {source}\n')

    # Quick overview
    print('Head:')
    print(df.head())
    print('\nInfo:')
    print(df.info())
    print('\nMissing values:')
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    print(pd.DataFrame({'missing': missing, 'pct': missing_pct})[lambda x: x['missing'] > 0])

    # Target balance
    print('\nLoan Status distribution:')
    print(df['Loan_Status'].value_counts(normalize=True).mul(100).round(2))

    # Basic stats for numeric
    numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    print('\nNumeric summary:')
    print(df[numeric_cols].describe().T)

    # Simple EDA plots (saved)
    plt.figure()
    sns.countplot(x='Loan_Status', data=df)
    plt.title('Loan Approval Distribution')
    plt.savefig(os.path.join(OUTPUT_DIR, 'loan_status_distribution.png'))
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(df['ApplicantIncome'], bins=50, kde=True)
    plt.title('Applicant Income Distribution')
    plt.savefig(os.path.join(OUTPUT_DIR, 'applicant_income_dist.png'))
    plt.close()

    # Correlation heatmap for numeric
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
    plt.title('Numeric Feature Correlations')
    plt.savefig(os.path.join(OUTPUT_DIR, 'numeric_correlations.png'))
    plt.close()

    # Preprocessing
    df_proc = df.copy()
    # Fill missing values if any
    for col in ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']:
        if df_proc[col].isnull().any():
            df_proc[col].fillna(df_proc[col].mode()[0], inplace=True)
    for col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
        if df_proc[col].isnull().any():
            df_proc[col].fillna(df_proc[col].median(), inplace=True)

    # Encode categorical features
    target_le = LabelEncoder()
    df_proc['Loan_Status'] = target_le.fit_transform(df_proc['Loan_Status'])

    cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
    df_proc = pd.get_dummies(df_proc, columns=cat_cols, drop_first=True)

    X = df_proc.drop('Loan_Status', axis=1)
    y = df_proc['Loan_Status']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale numeric features
    scaler = StandardScaler()
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Models
    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)
    y_proba_lr = lr.predict_proba(X_test)[:, 1]

    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]

    # Evaluation helper
    def eval_model(name, y_true, y_pred, y_proba=None):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        roc = roc_auc_score(y_true, y_proba) if y_proba is not None else None
        print(f"\n{name} evaluation:")
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1: {f1:.4f}")
        if roc is not None:
            print(f"ROC-AUC: {roc:.4f}")
        print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
        print("Classification Report:\n", classification_report(y_true, y_pred))

    eval_model('Logistic Regression', y_test, y_pred_lr, y_proba_lr)
    eval_model('Random Forest', y_test, y_pred_rf, y_proba_rf)

    # ROC curve plot
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
    plt.figure()
    plt.plot(fpr_lr, tpr_lr, label='Logistic (AUC={:.3f})'.format(roc_auc_score(y_test, y_proba_lr)))
    plt.plot(fpr_rf, tpr_rf, label='RandomForest (AUC={:.3f})'.format(roc_auc_score(y_test, y_proba_rf)))
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curves.png'))
    plt.close()

    # Confusion matrix heatmap for best model (choose by ROC-AUC)
    best = rf if roc_auc_score(y_test, y_proba_rf) >= roc_auc_score(y_test, y_proba_lr) else lr
    best_name = 'RandomForest' if best is rf else 'LogisticRegression'
    cm = confusion_matrix(y_test, best.predict(X_test))
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{best_name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(OUTPUT_DIR, f'{best_name}_confusion_matrix.png'))
    plt.close()

    # Feature importances (Random Forest)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(8,10))
    importances.head(20).plot(kind='barh')
    plt.gca().invert_yaxis()
    plt.title('Random Forest Feature Importances')
    plt.savefig(os.path.join(OUTPUT_DIR, 'rf_feature_importances.png'))
    plt.close()

    # Save models and scaler
    joblib.dump(lr, os.path.join(OUTPUT_DIR, 'logistic_model.joblib'))
    joblib.dump(rf, os.path.join(OUTPUT_DIR, 'randomforest_model.joblib'))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.joblib'))

    # Save a short report
    report = {
        'lr_accuracy': accuracy_score(y_test, y_pred_lr),
        'lr_roc_auc': roc_auc_score(y_test, y_proba_lr),
        'rf_accuracy': accuracy_score(y_test, y_pred_rf),
        'rf_roc_auc': roc_auc_score(y_test, y_proba_rf),
        'n_samples': len(df)
    }
    pd.Series(report).to_csv(os.path.join(OUTPUT_DIR, 'report.csv'))

    print(f"\nAll outputs saved in: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

