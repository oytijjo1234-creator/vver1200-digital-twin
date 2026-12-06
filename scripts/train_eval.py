import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.surrogate_model import (
    MultiTargetSurrogate,
    add_physics_features,
    compute_centerline_from_clad,
)

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "vver1200_fuel_pin_data.csv")
MODEL_OUT = os.path.join(PROJECT_ROOT, "models", "best_vver1200_surrogate.joblib")

TARGET_COLS = ["T_clad_out", "T_centerline", "DNBR"]


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run scripts/data_generator.py first."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"[*] Loaded dataset with {len(df):,} rows.")

    df_feat = add_physics_features(df)
    feature_cols = [c for c in df_feat.columns if c not in TARGET_COLS]

    X = df_feat[feature_cols]
    y_df = df_feat[TARGET_COLS].copy()

    base_center_train = compute_centerline_from_clad(
        y_df["T_clad_out"].to_numpy(),
        df_feat["q_local_w"].to_numpy(),
        df_feat["Burnup"].to_numpy(),
    )
    raw_res = y_df["T_centerline"].to_numpy() - base_center_train
    y_df["T_centerline_res"] = np.clip(raw_res, -350.0, 350.0)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_df, test_size=0.20, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    clad_params = dict(
        n_estimators=2500,
        learning_rate=0.015,
        max_depth=9,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
        early_stopping_rounds=60,
    )

    center_res_params = dict(
        n_estimators=3000,
        learning_rate=0.015,
        max_depth=10,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
        early_stopping_rounds=60,
    )

    dnbr_params = dict(
        n_estimators=2500,
        learning_rate=0.015,
        max_depth=9,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
        early_stopping_rounds=60,
    )

    reg_clad = XGBRegressor(**clad_params)
    reg_clad.fit(
        X_train,
        y_train["T_clad_out"],
        eval_set=[(X_val, y_val["T_clad_out"])],
        verbose=False,
    )

    reg_center_res = XGBRegressor(**center_res_params)
    reg_center_res.fit(
        X_train,
        y_train["T_centerline_res"],
        eval_set=[(X_val, y_val["T_centerline_res"])],
        verbose=False,
    )

    reg_dnbr = XGBRegressor(**dnbr_params)
    reg_dnbr.fit(
        X_train,
        y_train["DNBR"],
        eval_set=[(X_val, y_val["DNBR"])],
        verbose=False,
    )

    models_dict = {
        "T_clad_out": reg_clad,
        "T_centerline_res": reg_center_res,
        "DNBR": reg_dnbr,
    }

    surrogate = MultiTargetSurrogate(models_dict, feature_cols)
    preds_test = surrogate.predict(X_test)

    for idx, col in enumerate(TARGET_COLS):
        y_true = y_test[col].to_numpy()
        y_hat = preds_test[:, idx]
        rmse = np.sqrt(mean_squared_error(y_true, y_hat))
        mae = mean_absolute_error(y_true, y_hat)
        r2 = r2_score(y_true, y_hat)
        print(f"[{col}] Test RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.5f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(surrogate, MODEL_OUT)
    print(f"[DONE] Saved cascade surrogate model to {MODEL_OUT}")


if __name__ == "__main__":
    main()