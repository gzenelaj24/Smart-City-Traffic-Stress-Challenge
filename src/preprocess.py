from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42
TARGET = "stress_index"
CATEGORICAL = ["weather_condition", "driver_experience_level"]
CV = KFold(5, shuffle=True, random_state=SEED)  # the whole team uses these folds


def load_data():
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    X = train.drop(columns=["id", TARGET])
    y = train[TARGET]
    X_test = test.drop(columns="id")
    return X, y, X_test, test["id"]


def add_features(X):

    X = X.copy()

    return X


def build_preprocessor():
    columns = ColumnTransformer([
        ("num", StandardScaler(), make_column_selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(FunctionTransformer(add_features), columns)