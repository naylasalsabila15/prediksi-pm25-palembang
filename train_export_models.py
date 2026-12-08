"""Skrip untuk melatih ulang dan mengekspor artefak model final PM2.5 Kota Palembang.

Seluruh tahapan prapemrosesan (Time Interpolation), pembentukan 20 fitur,
pembagian data 80/20 (random_state=42), dan hyperparameter RF_BEST/XGB_BEST
disusun persis sesuai notebook Code_Palembang_Fixed_(1).ipynb.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data_palembang.csv"

FEATURE_COLS_RAW = [
    "suhu_2m_C",
    "kelembapan_persen",
    "tekanan_hPa",
    "kecepatan_angin_kmh",
    "arah_angin_derajat",
    "curah_hujan_mm",
]

# Hyperparameter terbaik hasil tuning RandomizedSearchCV (Langkah 4A)
RF_BEST = {
    "max_depth": 8,
    "max_features": 0.3,
    "min_samples_leaf": 3,
    "min_samples_split": 6,
    "n_estimators": 430,
}

XGB_BEST = {
    "colsample_bytree": 0.7019180855290204,
    "learning_rate": 0.01908491459525742,
    "max_depth": 4,
    "min_child_weight": 4,
    "n_estimators": 467,
    "reg_lambda": 2.8919318103409593,
    "subsample": 0.7988994023569542,
}


def hitung_metrik(actual, pred) -> dict:
    """Menghitung RMSE, MAE, MAPE, sMAPE, dan R2 dengan penjagaan non-negatif."""
    actual = np.asarray(actual)
    pred = np.clip(np.asarray(pred), 0, None)
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    mask = actual > 1.0
    mape = float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100)
    smape = float(
        np.mean(2.0 * np.abs(pred - actual) / (np.abs(actual) + np.abs(pred) + 1e-9))
        * 100
    )
    r2 = float(r2_score(actual, pred))
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "sMAPE": smape, "R2": r2}


def main() -> None:
    """Memuat data, melakukan Time Interpolation, membentuk 20 fitur, dan mengekspor model."""
    df = pd.read_csv(DATA_PATH, parse_dates=["waktu"], index_col="waktu").sort_index()

    # Langkah 2B: Filter anomali fisis & Time Interpolation
    df_clean = df.copy()
    df_clean.loc[(df_clean["pm25"] < 0) | (df_clean["pm25"] > 500), "pm25"] = np.nan
    df_clean["pm25"] = df_clean["pm25"].interpolate(method="time").ffill().bfill()

    # Langkah 3A: Pembentukan 20 fitur turunan
    rad_wind = np.radians(df_clean["arah_angin_derajat"])
    df_clean["u_wind"] = -df_clean["kecepatan_angin_kmh"] * np.sin(rad_wind)
    df_clean["v_wind"] = -df_clean["kecepatan_angin_kmh"] * np.cos(rad_wind)

    doy = df_clean.index.day_of_year
    df_clean["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df_clean["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    df_clean["bulan_num"] = df_clean.index.month
    df_clean["hari_minggu"] = df_clean.index.day_of_week

    df_clean["hujan_roll3"] = df_clean["curah_hujan_mm"].rolling(3, min_periods=1).mean()
    df_clean["hujan_roll7"] = df_clean["curah_hujan_mm"].rolling(7, min_periods=1).mean()
    df_clean["kelembapan_roll3"] = (
        df_clean["kelembapan_persen"].rolling(3, min_periods=1).mean()
    )
    df_clean["suhu_roll3"] = df_clean["suhu_2m_C"].rolling(3, min_periods=1).mean()
    df_clean["tekanan_roll3"] = df_clean["tekanan_hPa"].rolling(3, min_periods=1).mean()

    df_clean["pm25_lag1"] = df_clean["pm25"].shift(1)
    df_clean["pm25_lag2"] = df_clean["pm25"].shift(2)
    df_clean["pm25_roll3"] = df_clean["pm25"].shift(1).rolling(3, min_periods=1).mean()

    df_model = df_clean.dropna().copy()
    all_features = [c for c in df_model.columns if c != "pm25"]
    seasonal_cols = ["sin_doy", "cos_doy", "bulan_num", "hari_minggu"]
    meteo_features = [
        c for c in all_features if "pm25" not in c and c not in seasonal_cols
    ]

    X = df_model[all_features]
    y = df_model["pm25"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    # Model Penuh (20 fitur)
    rf_model = RandomForestRegressor(**RF_BEST, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    xgb_model = xgb.XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1, verbosity=0)
    xgb_model.fit(X_train, y_train)

    # Model Cuaca Murni (13 fitur, tanpa riwayat PM2.5 dan tanpa kalender)
    rf_cuaca = RandomForestRegressor(**RF_BEST, random_state=42, n_jobs=-1)
    rf_cuaca.fit(X_train[meteo_features], y_train)

    xgb_cuaca = xgb.XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1, verbosity=0)
    xgb_cuaca.fit(X_train[meteo_features], y_train)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_rf = cross_val_score(rf_model, X, y, cv=kf, scoring="r2", n_jobs=-1)
    cv_xgb = cross_val_score(xgb_model, X, y, cv=kf, scoring="r2", n_jobs=-1)

    metrics = {
        "rf_full": {
            "train": hitung_metrik(y_train, rf_model.predict(X_train)),
            "test": hitung_metrik(y_test, rf_model.predict(X_test)),
            "cv_mean": float(cv_rf.mean()),
            "cv_std": float(cv_rf.std()),
        },
        "xgb_full": {
            "train": hitung_metrik(y_train, xgb_model.predict(X_train)),
            "test": hitung_metrik(y_test, xgb_model.predict(X_test)),
            "cv_mean": float(cv_xgb.mean()),
            "cv_std": float(cv_xgb.std()),
        },
        "rf_cuaca": hitung_metrik(y_test, rf_cuaca.predict(X_test[meteo_features])),
        "xgb_cuaca": hitung_metrik(y_test, xgb_cuaca.predict(X_test[meteo_features])),
    }

    metadata = {
        "all_features": all_features,
        "meteo_features": meteo_features,
        "raw_features": FEATURE_COLS_RAW,
        "metrics": metrics,
        "n_total": int(len(df_model)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_dates": sorted([d.strftime("%Y-%m-%d") for d in X_test.index]),
    }

    joblib.dump(rf_model, BASE_DIR / "rf_pm25_palembang.joblib", compress=3)
    joblib.dump(xgb_model, BASE_DIR / "xgb_pm25_palembang.joblib", compress=3)
    joblib.dump(rf_cuaca, BASE_DIR / "rf_cuaca_murni.joblib", compress=3)
    joblib.dump(xgb_cuaca, BASE_DIR / "xgb_cuaca_murni.joblib", compress=3)
    joblib.dump(metadata, BASE_DIR / "model_metadata.joblib", compress=3)
    df_clean.to_csv(BASE_DIR / "data_palembang_clean.csv")

    print("RF Full Test :", metrics["rf_full"]["test"])
    print("XGB Full Test:", metrics["xgb_full"]["test"])
    print("RF Cuaca Test:", metrics["rf_cuaca"])
    print("XGB Cuaca Test:", metrics["xgb_cuaca"])
    print("Semua artefak model berhasil disimpan ke:", BASE_DIR)


if __name__ == "__main__":
    main()
