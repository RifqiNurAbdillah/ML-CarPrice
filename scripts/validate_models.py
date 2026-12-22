"""Validasi 10 model .pkl terhadap angka notebook.

Membangun ulang preprocessing identik dengan notebook Untitled3.ipynb,
lalu membandingkan R2($)/MAE/RMSE hasil model tersimpan dengan nilai notebook.
"""
import sys, types, importlib, warnings, json, glob, os

import numpy as np

# Shim untuk pickle numpy 2.x pada env numpy 1.x
if not hasattr(np, "_core_shim_done"):
    sys.modules["numpy._core"] = np.core
    for sub in ["multiarray", "numeric", "numerictypes", "umath", "_multiarray_umath",
                "_methods", "_exceptions", "_ufunc", "_string_helpers", "_type_aliases",
                "_dtype", "_shape", "fromnumeric", "function_base"]:
        try:
            sys.modules["numpy._core." + sub] = importlib.import_module("numpy.core." + sub)
        except Exception:
            pass
    np._core_shim_done = True

warnings.filterwarnings("ignore")

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def root_mean_squared_error(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_features(csv_path):
    df = pd.read_csv(csv_path)
    df["doornumber"] = df["doornumber"].map({"two": 2, "four": 4})
    df["cylindernumber"] = df["cylindernumber"].map({
        "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12})
    df["fueltype"] = df["fueltype"].map({"gas": 0, "diesel": 1})
    df["aspiration"] = df["aspiration"].map({"std": 0, "turbo": 1})
    df["enginelocation"] = df["enginelocation"].map({"front": 0, "rear": 1})
    df["brand"] = df["CarName"].apply(lambda x: x.split(" ")[0].lower())
    df["brand"] = df["brand"].replace({
        "maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota",
        "vokswagen": "volkswagen", "vw": "volkswagen"})
    df = df.drop(["car_ID", "CarName"], axis=1)
    ohe_cols = ["brand", "carbody", "drivewheel", "enginetype", "fuelsystem"]
    df_encoded = pd.get_dummies(df, columns=ohe_cols, drop_first=True, dtype=int)
    df_norm = df_encoded.copy()
    for col in ["enginesize", "horsepower", "wheelbase", "price"]:
        df_norm[col] = np.log10(df_norm[col])
    return df_norm


NOTEBOOK = {
    "all_linear_reg": (0.9329, 1546.05, 2301.10),
    "all_ridge_cv": (0.9211, 1570.34, 2495.43),
    "all_lasso_cv": (0.9392, 1548.21, 2190.01),
    "all_elasticnet_cv": (0.9385, 1521.07, 2203.40),
    "all_random_forest": (0.9575, 1294.69, 1830.68),
    "kbest14_linear_reg": (0.8506, 2092.79, 3434.23),
    "kbest14_ridge_cv": (0.8456, 2053.26, 3491.47),
    "kbest14_lasso_cv": (0.8431, 2062.08, 3519.78),
    "kbest14_elasticnet_cv": (0.8387, 2068.49, 3568.52),
    "kbest14_random_forest": (0.9594, 1214.95, 1791.19),
}


def main():
    df_norm = build_features(os.path.join(ROOT, "data", "CarPrice_Assignment.csv"))
    X = df_norm.drop(columns=["price"])
    y = df_norm["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_test_dollar = 10 ** y_test

    with open(os.path.join(ROOT, "models", "feature_columns.json"), "w") as f:
        json.dump(X.columns.tolist(), f, indent=2)

    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "semua_10_model", "*.pkl"))):
        key = os.path.splitext(os.path.basename(path))[0]
        bundle = joblib.load(path)
        feats = bundle["features"]
        scaler = bundle["scaler"]
        Xte = X_test[feats]
        if scaler is not None:
            Xte = pd.DataFrame(scaler.transform(X_test), columns=X.columns)[feats]
        pred = 10 ** bundle["model"].predict(Xte)
        r2 = r2_score(y_test_dollar, pred)
        mae = mean_absolute_error(y_test_dollar, pred)
        rmse = root_mean_squared_error(y_test_dollar, pred)
        nb = NOTEBOOK[key]
        ok = abs(r2 - nb[0]) < 5e-3 and abs(mae - nb[1]) < 5 and abs(rmse - nb[2]) < 5
        rows.append({
            "model": key, "R2": round(r2, 4), "MAE": round(mae, 2), "RMSE": round(rmse, 2),
            "nb_R2": nb[0], "nb_MAE": nb[1], "nb_RMSE": nb[2], "match": "OK" if ok else "BEDA",
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("\nmatch:", (out["match"] == "OK").sum(), "/ 10")


if __name__ == "__main__":
    main()
