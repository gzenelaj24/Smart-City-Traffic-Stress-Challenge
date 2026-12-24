import numpy as np, pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = Path(__file__).resolve().parent.parent / "data"
train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
X, y = train.drop(columns=["id", "stress_index"]), train["stress_index"]
cat = ["weather_condition", "driver_experience_level"]
num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(), cat)])
cv = KFold(5, shuffle=True, random_state=SEED)   # whole team uses these folds

models = {
    "ridge": Ridge(),
    "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "hist_gbm": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=SEED),
    "mlp": MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=SEED),
}
scores = {}
for name, model in models.items():
    s = -cross_val_score(make_pipeline(prep, model), X, y, cv=cv, scoring="neg_root_mean_squared_error")
    scores[name] = s.mean()
    print(f"{name:14s} RMSE {s.mean():.3f} +/- {s.std():.3f}")

best = min(scores, key=scores.get)
pred = make_pipeline(prep, models[best]).fit(X, y).predict(test.drop(columns="id")).clip(0, 100)
pd.DataFrame({"id": test["id"], "stress_index": pred.round(2)}).to_csv(DATA / "submission.csv", index=False)
print("saved submission.csv using", best)