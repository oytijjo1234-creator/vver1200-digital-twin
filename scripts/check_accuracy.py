import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.surrogate_model import BASE_FEATURES, MultiTargetSurrogate, add_physics_features  # noqa: F401

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "vver1200_fuel_pin_data.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_vver1200_surrogate.joblib")
TARGET_COLS = ["T_clad_out", "T_centerline", "DNBR"]


def main():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    _, df_test = train_test_split(df, test_size=0.10, random_state=42)
    X_test = df_test[BASE_FEATURES].to_numpy()
    preds = model.predict(X_test)

    print(f"=== MODEL ACCURACY REPORT (Test Samples: {len(df_test):,}) ===\n")
    for idx, col in enumerate(TARGET_COLS):
        y_true = df_test[col].to_numpy()
        y_hat = preds[:, idx]

        mae = mean_absolute_error(y_true, y_hat)
        rmse = np.sqrt(mean_squared_error(y_true, y_hat))
        r2 = r2_score(y_true, y_hat)
        mape = np.mean(np.abs((y_true - y_hat) / np.maximum(np.abs(y_true), 1e-6))) * 100.0
        accuracy_pct = 100.0 - mape
        max_err = np.max(np.abs(y_true - y_hat))

        print(f"Target: {col}")
        print(f"  Accuracy : {accuracy_pct:.3f}% (MAPE: {mape:.3f}%)")
        print(f"  R2 Score : {r2:.5f}")
        print(f"  MAE      : {mae:.4f}")
        print(f"  RMSE     : {rmse:.4f}")
        print(f"  Max Error: {max_err:.4f}\n")


if __name__ == "__main__":
    main()