import joblib
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
TRAIN_PATH = BASE_DIR / "train.csv"

ORDINAL_MAPPINGS = {
    "ExterQual": {"Fa": 1, "TA": 2, "Gd": 3, "Ex": 4},
    "ExterCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtQual": {"Fa": 1, "TA": 2, "Gd": 3, "Ex": 4},
    "BsmtCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4},
    "BsmtExposure": {"No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "HeatingQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "KitchenQual": {"Fa": 1, "TA": 2, "Gd": 3, "Ex": 4},
    "Functional": {"Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "GarageFinish": {"Unf": 1, "RFn": 2, "Fin": 3},
    "GarageQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "LandSlope": {"Sev": 1, "Mod": 2, "Gtl": 3},
    "PavedDrive": {"N": 1, "P": 2, "Y": 3}
}

ONEHOT_FIELDS = [
    "MSZoning", "Street", "LotShape", "LotConfig", "LandContour", "Utilities",
    "BldgType", "HouseStyle", "RoofStyle", "RoofMatl", "Foundation",
    "Heating", "CentralAir", "Electrical", "GarageType", "Condition1",
    "Condition2", "SaleType", "SaleCondition"
]

EXTERIOR_FIELDS = ["Exterior1st", "Exterior2nd"]

NUMERIC_FIELDS = [
    "LotArea", "GrLivArea", "LotFrontage", "OverallQual", "OverallCond",
    "YearBuilt", "YearRemodAdd", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2",
    "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "LowQualFinSF",
    "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath", "BedroomAbvGr",
    "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageCars",
    "GarageArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch",
    "ScreenPorch", "PoolArea", "MiscVal", "MoSold", "YrSold"
]

IMPORTANT_NUMERIC_FIELDS = [
    "LotArea", "GrLivArea", "OverallQual", "OverallCond",
    "YearBuilt", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF"
]

IMPORTANT_CATEGORICAL_FIELDS = [
    "MSZoning", "SaleType", "Exterior1st", "GarageType", "Condition1"
]

FIELD_LABELS = {
    "LotArea": "Lot Area (sq ft)",
    "GrLivArea": "Ground Living Area (sq ft)",
    "OverallQual": "Overall Quality",
    "OverallCond": "Overall Condition",
    "YearBuilt": "Year Built",
    "TotalBsmtSF": "Total Basement SF",
    "1stFlrSF": "1st Floor SF",
    "2ndFlrSF": "2nd Floor SF",
    "MSZoning": "Zoning",
    "SaleType": "Sale Type",
    "Exterior1st": "Exterior Material",
    "GarageType": "Garage Type",
    "Condition1": "Primary Street Condition"
}

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)

@st.cache_data
def load_training_metadata():
    data = pd.read_csv(TRAIN_PATH)
    data = data[data["GrLivArea"] < 4000]
    data = data[data["SalePrice"] < 700000]

    null_pct = data.isnull().sum() / len(data) * 100
    removed = null_pct[null_pct > 20].index.tolist()
    data = data.drop(columns=removed)

    numeric_columns = [c for c in data.select_dtypes(include=["int64", "float64"]).columns if c != "SalePrice"]
    numeric_defaults = data[numeric_columns].median().to_dict()

    categories = {
        col: sorted(data[col].dropna().astype(str).unique().tolist())
        for col in data.select_dtypes(include=["object"]).columns
    }

    # Transform target and skewed numeric features for model training,
    # but keep raw defaults for input widgets.
    data["SalePrice"] = np.log1p(data["SalePrice"])
    data["LotArea"] = np.log1p(data["LotArea"])
    data["GrLivArea"] = np.log1p(data["GrLivArea"])

    neighborhood_map = data.groupby("Neighborhood")["SalePrice"].mean().to_dict()
    return numeric_defaults, categories, neighborhood_map

@st.cache_data
def build_feature_template(_scaler):
    columns = list(_scaler.feature_names_in_)
    return pd.DataFrame(0.0, index=[0], columns=columns)


def set_one_hot(feature_frame, field, value):
    if value is None or value == "":
        return
    column_name = f"{field}_{value}"
    if column_name in feature_frame.columns:
        feature_frame.at[0, column_name] = 1.0


def format_currency(value: float) -> str:
    return f"₹{value:,.2f}"


def build_feature_vector(inputs, scaler, defaults, categories, neighborhood_map):
    X = build_feature_template(scaler)

    for col, default_value in defaults.items():
        if col in X.columns:
            X.at[0, col] = float(default_value)

    for name, value in inputs["numeric"].items():
        if name not in X.columns:
            continue
        if name in {"LotArea", "GrLivArea"}:
            X.at[0, name] = np.log1p(value)
        else:
            X.at[0, name] = float(value)

    for name, selection in inputs["ordinal"].items():
        if name in X.columns and selection in ORDINAL_MAPPINGS.get(name, {}):
            X.at[0, name] = float(ORDINAL_MAPPINGS[name][selection])

    if "Neighborhood" in X.columns:
        neighborhood_value = inputs.get("Neighborhood") or inputs.get("nominal", {}).get("Neighborhood")
        X.at[0, "Neighborhood"] = float(
            neighborhood_map.get(neighborhood_value, np.mean(list(neighborhood_map.values())))
        )

    for field, value in inputs["nominal"].items():
        set_one_hot(X, field, value)

    for field in EXTERIOR_FIELDS:
        exterior_value = inputs.get(field)
        if not exterior_value:
            continue
        set_one_hot(X, field, exterior_value)
        if f"{field}_{exterior_value}" not in X.columns and f"{field}_Other" in X.columns:
            X.at[0, f"{field}_Other"] = 1.0

    return X


def main():
    st.set_page_config(page_title="House Price Predictor", layout="wide")
    st.title("🏠 House Price Prediction")
    st.write("Enter home details and predict the sale price using the trained model.")

    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not TRAIN_PATH.exists():
        st.error(
            "Required files are missing: house_price_model.pkl, scaler.pkl, and train.csv must all exist in the app folder."
        )
        return

    model = load_model()
    scaler = load_scaler()
    defaults, categories, neighborhood_map = load_training_metadata()

    st.markdown("---")

    with st.form(key="house_price_form"):
        left, right = st.columns(2)

        with left:
            numeric_inputs = {
                field: st.number_input(
                    FIELD_LABELS.get(field, field),
                    min_value=0.0,
                    max_value=200000.0,
                    value=float(defaults.get(field, 0.0))
                )
                for field in [
                    "LotArea", "GrLivArea", "OverallQual", "OverallCond",
                    "YearBuilt", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF"
                ]
            }

        with right:
            nominal_inputs = {}
            for field in ["MSZoning", "SaleType", "Exterior1st", "GarageType", "Condition1"]:
                options = categories.get(field, [])
                if not options:
                    continue
                nominal_inputs[field] = st.selectbox(
                    FIELD_LABELS.get(field, field),
                    options,
                    index=0
                )

            neighborhood_options = categories.get("Neighborhood", [])
            nominal_inputs["Neighborhood"] = st.selectbox(
                FIELD_LABELS.get("Neighborhood", "Neighborhood"),
                neighborhood_options,
                index=0
            )

        submitted = st.form_submit_button("Predict price")

    if submitted:
        feature_inputs = {
            "numeric": numeric_inputs,
            "ordinal": {},
            "nominal": nominal_inputs
        }

        X = build_feature_vector(feature_inputs, scaler, defaults, categories, neighborhood_map)
        X_scaled = scaler.transform(X)
        prediction_log = model.predict(X_scaled)[0]
        predicted_price = np.expm1(prediction_log)

        st.markdown("---")
        st.subheader("Prediction result")
        st.metric("Predicted Sale Price", format_currency(predicted_price))
        st.write(f"Model output (log price): {prediction_log:.4f}")
        

if __name__ == "__main__":
    main()

