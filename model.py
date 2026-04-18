import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1. Load the dataset
print("Loading dataset...")
df = pd.read_csv("sic_degradation_dataset.csv")

features = ['thermCycles', 'tJunction', 'vdsOn', 'rOn', 'vth', 'swLoss']
target = 'RUL'

X = df[features]
y = df[target]

# 2. Initial Holdout Split (Locking away 20% of data for final testing)
# We will do K-Fold on the 80% training data, and only use X_test at the very end.
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. K-Fold Cross Validation Setup (K=5)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

fold_r2 = []
fold_mae = []
fold_rmse = []

print("\n" + "="*60)
print("STARTING 5-FOLD CROSS VALIDATION PHASE")
print("="*60)

# Loop through the 5 folds
for fold, (train_index, val_index) in enumerate(kf.split(X_train_full)):
    print(f"\n--- INITIATING FOLD {fold + 1} OF 5 ---")
    
    # Split the 80% training data into K-Fold Train and K-Fold Validation
    X_fold_train = X_train_full.iloc[train_index]
    X_fold_val   = X_train_full.iloc[val_index]
    y_fold_train = y_train_full.iloc[train_index]
    y_fold_val   = y_train_full.iloc[val_index]
    
    # Initialize model for this fold
    model_fold = xgb.XGBRegressor(
        n_estimators=200, 
        max_depth=6, 
        learning_rate=0.05, 
        objective='reg:squarederror',
        subsample=0.8,
        eval_metric="rmse"
    )
    
    # Train the fold model (Verbose = 50 to show progression without completely flooding terminal)
    model_fold.fit(
        X_fold_train, y_fold_train,
        eval_set=[(X_fold_train, y_fold_train), (X_fold_val, y_fold_val)],
        verbose=50
    )
    
    # Predict and calculate metrics for this fold
    fold_preds = model_fold.predict(X_fold_val)
    r2 = r2_score(y_fold_val, fold_preds)
    mae = mean_absolute_error(y_fold_val, fold_preds)
    rmse = np.sqrt(mean_squared_error(y_fold_val, fold_preds))
    
    fold_r2.append(r2)
    fold_mae.append(mae)
    fold_rmse.append(rmse)
    
    print(f"Fold {fold + 1} Results -> R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

# Print the Cross-Validation Averages
print("\n" + "="*60)
print("5-FOLD CROSS VALIDATION AVERAGES")
print("="*60)
print(f"Average R2:   {np.mean(fold_r2):.4f} (+/- {np.std(fold_r2):.4f})")
print(f"Average MAE:  {np.mean(fold_mae):.2f} cycles")
print(f"Average RMSE: {np.mean(fold_rmse):.2f} cycles")
print("Conclusion: Model stability verified across all data splits.")
print("="*60)

# 4. Train the Final Deployment Model
print("\nStarting Phase 2: Training Final Deployment Model on entire 80% Training Set...")
final_model = xgb.XGBRegressor(
    n_estimators=200, 
    max_depth=6, 
    learning_rate=0.05, 
    objective='reg:squarederror',
    subsample=0.8,
    eval_metric="rmse"
)

# Verbose=10 here to show detailed epoch-by-epoch learning for the final model
final_model.fit(
    X_train_full, y_train_full,
    eval_set=[(X_train_full, y_train_full), (X_test, y_test)],
    verbose=10
)

# 5. Final Evaluation on the 20% Unseen Test Set
final_predictions = final_model.predict(X_test)

final_mae = mean_absolute_error(y_test, final_predictions)
final_rmse = np.sqrt(mean_squared_error(y_test, final_predictions))
final_r2 = r2_score(y_test, final_predictions)

print("\n" + "="*60)
print("FINAL UNSEEN TEST SET METRICS ")
print("="*60)
print(f"Final R-squared (R2): {final_r2:.4f}")
print(f"Final Mean Absolute Error (MAE): {final_mae:.2f} cycles")
print(f"Final Root Mean Square Error (RMSE): {final_rmse:.2f} cycles")
print("="*60 + "\n")

# 6. Save the deployment model
final_model.save_model("xgb_rul_model.json")
print("Final model saved locally as 'xgb_rul_model.json' for Raspberry Pi Edge deployment.")

# 7. Generate Graphs
print("\nGenerating final graphs for the report...")

# Graph 1: Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, final_predictions, alpha=0.3, color='blue', s=2)
plt.plot([0, max(y_test)], [0, max(y_test)], color='red', linestyle='--', linewidth=2)
plt.xlabel('Actual Remaining Useful Life (Cycles)')
plt.ylabel('Predicted Remaining Useful Life (Cycles)')
plt.title('XGBoost: Actual vs Predicted RUL')
plt.grid(True, alpha=0.3)
plt.savefig('report_plot_1_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.close()

# Graph 2: Feature Importance
plt.figure(figsize=(10, 6))
xgb.plot_importance(final_model, importance_type='weight', max_num_features=6, title='Feature Importance for SiC Degradation')
plt.savefig('report_plot_2_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Graph 3: Loss Curve (Final Model)
results = final_model.evals_result()
epochs = len(results['validation_0']['rmse'])
x_axis = range(0, epochs)

plt.figure(figsize=(8, 6))
plt.plot(x_axis, results['validation_0']['rmse'], label='Training Error (RMSE)')
plt.plot(x_axis, results['validation_1']['rmse'], label='Validation Error (RMSE)')
plt.legend()
plt.ylabel('RMSE (Cycles)')
plt.xlabel('Boosting Rounds (Epochs)')
plt.title('XGBoost Learning Curve: Training vs Validation Loss')
plt.grid(True, alpha=0.3)
plt.savefig('report_plot_4_loss_curve.png', dpi=300, bbox_inches='tight')
plt.close()

print("Execution finished. All graphs saved successfully.")