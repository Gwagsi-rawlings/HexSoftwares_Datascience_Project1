import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib

"""Simple Linear Regression on California Housing dataset

This script:
- Loads the California housing dataset from scikit-learn
- Selects a small set of meaningful features
- Handles missing values (if any) and normalizes features
- Trains a LinearRegression model
- Evaluates model (MSE, RMSE, R^2, cross-val)
- Saves plots: predicted_vs_actual, residuals, coefficients
- Saves the trained model to disk
"""

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def main():
	sns.set_style('whitegrid')

	# Load dataset
	cal = fetch_california_housing(as_frame=True)
	df = pd.concat([cal.frame.drop(columns=['MedHouseVal'], errors='ignore'),
					pd.Series(cal.target, name='MedHouseVal')], axis=1)

	print('\nDataset preview:')
	print(df.head())
	print('\nData info:')
	print(df.info())
	print('\nMissing values:')
	print(df.isnull().sum())

	# Feature selection (choose a few intuitive features)
	features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']
	X = df[features].copy()
	y = df['MedHouseVal'].copy()

	# Basic preprocessing: handle any missing values (none expected) and scale
	X = X.fillna(X.median())

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	# Train/test split
	X_train, X_test, y_train, y_test = train_test_split(
		X_scaled, y, test_size=0.2, random_state=42)

	# Train Linear Regression
	model = LinearRegression()
	model.fit(X_train, y_train)

	# Predictions
	y_pred = model.predict(X_test)

	# Evaluation
	mse = mean_squared_error(y_test, y_pred)
	rmse = np.sqrt(mse)
	r2 = r2_score(y_test, y_pred)
	cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')

	print('\nEvaluation metrics:')
	print(f'MSE: {mse:.4f}')
	print(f'RMSE: {rmse:.4f}')
	print(f'R^2: {r2:.4f}')
	print(f'Cross-validated R^2 (5-fold) mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')

	# Create output directory for plots
	plots_dir = os.path.join(OUT_DIR, 'TASK2_outputs')
	os.makedirs(plots_dir, exist_ok=True)

	# 1. Predicted vs Actual
	plt.figure(figsize=(8,6))
	plt.scatter(y_test, y_pred, alpha=0.5)
	plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
	plt.xlabel('Actual Median House Value')
	plt.ylabel('Predicted Median House Value')
	plt.title('Predicted vs Actual')
	ppath = os.path.join(plots_dir, 'predicted_vs_actual.png')
	plt.savefig(ppath)
	plt.close()

	# 2. Residuals distribution
	residuals = y_test - y_pred
	plt.figure(figsize=(8,6))
	sns.histplot(residuals, kde=True)
	plt.xlabel('Residual (Actual - Predicted)')
	plt.title('Residuals Distribution')
	plt.axvline(0, color='red', linestyle='--')
	rpath = os.path.join(plots_dir, 'residuals_distribution.png')
	plt.savefig(rpath)
	plt.close()

	# 3. Coefficients
	coef = pd.Series(model.coef_, index=features)
	coef_sorted = coef.sort_values()
	plt.figure(figsize=(8,6))
	coef_sorted.plot(kind='barh')
	plt.title('Regression Coefficients')
	cpath = os.path.join(plots_dir, 'coefficients.png')
	plt.xlabel('Coefficient value')
	plt.savefig(cpath)
	plt.close()

	# Save model and scaler
	model_path = os.path.join(plots_dir, 'linear_reg_model.joblib')
	scaler_path = os.path.join(plots_dir, 'scaler.joblib')
	joblib.dump(model, model_path)
	joblib.dump(scaler, scaler_path)

	# Save a short report
	report = {
		'mse': float(mse),
		'rmse': float(rmse),
		'r2': float(r2),
		'cv_r2_mean': float(cv_scores.mean()),
		'cv_r2_std': float(cv_scores.std())
	}
	report_path = os.path.join(plots_dir, 'report.csv')
	pd.Series(report).to_csv(report_path, header=False)

	print(f"\nPlots and model saved to: {plots_dir}")
	print(f"Predicted vs Actual: {ppath}")
	print(f"Residuals distribution: {rpath}")
	print(f"Coefficients: {cpath}")
	print(f"Model saved to: {model_path}")


if __name__ == '__main__':
	main()

