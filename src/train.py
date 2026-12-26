import joblib
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

from preprocess import CV, DATA, ROOT, SEED, TARGET, build_preprocessor, load_data

MODELS = {
    "ridge": Ridge(),
    "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "hist_gbm": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=SEED),
    "mlp": MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=SEED),
    "ridge_poly2": make_pipeline(PolynomialFeatures(2), RidgeCV()),
    "spline_ridge" : make_pipeline(SplineTransformer(n_knots=5, degree=3),StandardScaler(),Ridge(alpha=1.0)),
    "ridge_poly3" : make_pipeline(PolynomialFeatures(degree=3, include_bias=False),StandardScaler(),RidgeCV(alphas=np.logspace(-4, 5, 50)),

)
}


def main():
    X, y, X_test, test_ids = load_data()

    scores = {}
    for name, model in MODELS.items():
        rmse = -cross_val_score(make_pipeline(build_preprocessor(), model), X, y, cv=CV,
                                scoring="neg_root_mean_squared_error")
        scores[name] = rmse.mean()
        print(f"{name:14s} RMSE {rmse.mean():.3f} +/- {rmse.std():.3f}")

    best = min(scores, key=scores.get)
    pipeline = make_pipeline(build_preprocessor(), MODELS[best]).fit(X, y)

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(pipeline, ROOT / "models" / "model.joblib")

    pred = pipeline.predict(X_test).clip(0, 100)
    pd.DataFrame({"id": test_ids, TARGET: pred.round(2)}).to_csv(DATA / "submission.csv", index=False)
    print("saved models/model.joblib and data/submission.csv using", best)


if __name__ == "__main__":
    main()