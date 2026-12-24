"""
core.py - shared code for the Carbon-Aware Scheduling Advisor (Phase 4).

It holds the data cleaning, the three Phase 2 models, training, saving/loading and the
helper functions used by app.py. The settings below are the tuned settings from Phase 2.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "DIC_Proj1_dataset.csv"
MODEL_DIR = BASE / "models"

TARGET = "carbon_emission_kg"
CAT_COLS = ["server_type", "cooling_type", "datacenter_region", "time_of_day", "energy_efficiency_class"]
NUM_COLS = ["workload_intensity", "cpu_utilization", "memory_utilization",
            "network_throughput_gbps", "inlet_temperature_c", "cooling_efficiency", "pue"]
FEATURES = NUM_COLS + CAT_COLS          # power and cost are NOT used (not known before a job runs)

REGIONS = ["APAC", "EU", "ME", "Unknown"]
TIMES = ["Night", "Off-Peak", "Peak"]
MODEL_NAMES = ["XGBoost", "Random Forest", "Linear Regression"]

# Results reported in the Phase 2 report, shown next to the app's numbers for comparison
PHASE2_RESULTS = {
    "XGBoost": {"RMSE": 8.872, "MAE": 5.628, "R2": 0.682},
    "Random Forest": {"RMSE": 9.010, "MAE": 5.754, "R2": 0.672},
    "Linear Regression": {"RMSE": 9.156, "MAE": 5.906, "R2": 0.661},
}


# ----------------------------------------------------------------------------- data
def clean_data(df):
    """Same cleaning as Phase 1/2: trim text, and region NA / empty -> Unknown."""
    df = df.copy()
    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    if "datacenter_region" in df.columns:
        df["datacenter_region"] = df["datacenter_region"].map(
            lambda v: "Unknown" if (pd.isna(v) or v in ("NA", "")) else v)
    return df


def load_dataset():
    """The built-in dataset (pandas reads the text NA as missing, exactly as in Phase 2)."""
    return clean_data(pd.read_csv(DATA_PATH))


def check_upload(df):
    """
    Check a user's file. Returns (clean_df, errors, warnings).
    errors   -> the file cannot be used
    warnings -> the file is used, but the user should know something
    """
    errors, warnings = [], []
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, ["Missing required columns: " + ", ".join(missing)], warnings

    df = clean_data(df)
    for c in NUM_COLS + ([TARGET] if TARGET in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    needed = FEATURES + ([TARGET] if TARGET in df.columns else [])
    df = df.dropna(subset=needed).reset_index(drop=True)
    if len(df) < before:
        warnings.append(f"{before - len(df)} rows had missing or non-numeric values and were skipped.")
    if df.empty:
        return None, ["No usable rows were left after checking the file."], warnings

    known = {"server_type": {"Compute", "Edge", "GPU", "Storage"},
             "cooling_type": {"Air", "Hybrid", "Liquid"},
             "time_of_day": set(TIMES),
             "datacenter_region": set(REGIONS),
             "energy_efficiency_class": {"High", "Medium", "Low"}}
    for c, ok in known.items():
        new = sorted(set(df[c].astype(str)) - ok)
        if new:
            warnings.append(f"'{c}' has values the models have not seen ({', '.join(new[:5])}). "
                            "They are treated as 'no category known'.")
    return df, errors, warnings


# ----------------------------------------------------------------------------- models
def make_pipeline(name, **xgb_params):
    """One scikit-learn pipeline = preprocessing + model (settings tuned in Phase 2)."""
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "Linear Regression":
        prep = ColumnTransformer([("num", StandardScaler(), NUM_COLS), ("cat", onehot, CAT_COLS)])
        model = LinearRegression()
    else:
        prep = ColumnTransformer([("num", "passthrough", NUM_COLS), ("cat", onehot, CAT_COLS)])
        if name == "Random Forest":
            model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features="sqrt",
                                          random_state=42, n_jobs=-1)
        else:
            params = dict(n_estimators=400, learning_rate=0.03, max_depth=3,
                          subsample=0.7, colsample_bytree=0.7, random_state=42, n_jobs=-1)
            params.update(xgb_params)
            model = XGBRegressor(**params)
    return Pipeline([("prep", prep), ("model", model)])


def get_split():
    """Same 80/20 split as Phase 2 (seed 42): 8,000 training rows, 2,000 test rows."""
    df = load_dataset()
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)


def score(y_true, y_pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def train_all():
    """Train the three models, save them, and save their test scores and importances."""
    X_train, X_test, y_train, y_test = get_split()
    MODEL_DIR.mkdir(exist_ok=True)
    info = {"n_train": len(X_train), "n_test": len(X_test), "models": {}}

    for name in MODEL_NAMES:
        pipe = make_pipeline(name).fit(X_train, y_train)
        joblib.dump(pipe, MODEL_DIR / (name.replace(" ", "_").lower() + ".joblib"))
        info["models"][name] = score(y_test, pipe.predict(X_test))
        print(f"{name:18s}", {k: round(v, 3) for k, v in info["models"][name].items()})
        if name == "XGBoost":
            # how much the error grows when one column is shuffled (columns are the original ones)
            imp = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=42,
                                         scoring="neg_root_mean_squared_error")
            info["importance"] = {c: float(v) for c, v in zip(FEATURES, imp.importances_mean)}

    info["settings"] = {
        "XGBoost": "400 trees, learning rate 0.03, depth 3, subsample 0.7, column subsample 0.7",
        "Random Forest": "200 trees, min leaf size 3, sqrt(features) per split, no depth limit",
        "Linear Regression": "ordinary least squares on standardized numbers + one-hot categories"}
    (MODEL_DIR / "info.json").write_text(json.dumps(info, indent=2))
    return info


def load_models():
    """Load saved models. If they are missing, train them first (takes under a minute)."""
    info_file = MODEL_DIR / "info.json"
    files = {n: MODEL_DIR / (n.replace(" ", "_").lower() + ".joblib") for n in MODEL_NAMES}
    if not info_file.exists() or not all(f.exists() for f in files.values()):
        train_all()
    models = {n: joblib.load(f) for n, f in files.items()}
    return models, json.loads(info_file.read_text())


def predict(model, df):
    """Predicted carbon in kg (never below 0)."""
    return np.clip(model.predict(df[FEATURES]), 0, None)


def scenario_grid(model, job):
    """Predict the same job in every region and time of day (12 combinations)."""
    rows = []
    for region in REGIONS:
        for time in TIMES:
            row = dict(job)
            row["datacenter_region"], row["time_of_day"] = region, time
            rows.append(row)
    grid = pd.DataFrame(rows)
    grid["Predicted carbon (kg)"] = predict(model, grid)
    return grid.rename(columns={"datacenter_region": "Region", "time_of_day": "Time of day"})


def quick_train_xgb(n_estimators, max_depth, learning_rate):
    """Train XGBoost with the user's own settings and return its test scores."""
    X_train, X_test, y_train, y_test = get_split()
    pipe = make_pipeline("XGBoost", n_estimators=n_estimators, max_depth=max_depth,
                         learning_rate=learning_rate).fit(X_train, y_train)
    return score(y_test, pipe.predict(X_test))


if __name__ == "__main__":
    train_all()
