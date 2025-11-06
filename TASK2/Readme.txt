

task2.py with a complete, self-contained script that:
Loads the California housing dataset (from scikit-learn)
Selects features: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup
Handles missing values (fills by median if present)
Scales features with StandardScaler
Trains a sklearn LinearRegression model
Evaluates with MSE, RMSE, R² and 5-fold cross-validated R²
Saves plots and the trained model to disk
Writes a small numeric report CSV
How I verified it

Executed the script in your virtual environment and captured printed results.
Key results (from the run)

MSE: 0.6422
RMSE: 0.8014
R² (test): 0.5099
5-fold cross-validated R² mean: 0.4906 (std 0.0361)
Files created (in workspace root)

predicted_vs_actual.png — Predicted vs actual scatter (with 1:1 line)
residuals_distribution.png — Residuals histogram with KDE
coefficients.png — Horizontal bar chart of model coefficients
linear_reg_model.joblib — Trained LinearRegression model (joblib)
scaler.joblib — Fitted StandardScaler (joblib)
report.csv — Small CSV with mse, rmse, r2, cross-val summary
How you can run it locally (PowerShell)

Activate your venv and run the script:
Notes, caveats, and next steps

Dataset: I used the California housing dataset (recommended instead of deprecated Boston dataset). If you specifically want Boston, I can adapt the script.
Performance: R² ≈ 0.51 — Linear regression explains ~51% of variance on this feature set. That's expected for a simple linear model and the selected features.
Improvements you might want:
Add regularization (Ridge, Lasso) to reduce overfitting and inspect coefficient shrinkage.
Try feature engineering (interaction terms, log transforms) and more features (Latitude/Longitude with spatial features).
Use cross-validated hyperparameter tuning (GridSearchCV) and evaluate with other metrics (MAE).
Add train/validation/test split and learning curves.
Reproducibility: model and scaler are saved to TASK2_outputs so you can load them later:
model = joblib.load('TASK2_outputs/linear_reg_model.joblib')
scaler = joblib.load('TASK2_outputs/scaler.joblib')
If you want, next I can:

Add Ridge/Lasso with grid search and compare results.
Produce an interactive Jupyter notebook with plots and explanations.
Switch to the Boston dataset (if you insist) or use another housing dataset you provide.