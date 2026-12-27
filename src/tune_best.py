import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from preprocess import CV, DATA, SEED, TARGET, build_preprocessor, load_data

X, y, X_test, test_ids = load_data()


SEARCHES = {
    "ridge_poly": (
        make_pipeline(build_preprocessor(), PolynomialFeatures(include_bias=False), StandardScaler(), Ridge()),
        {
            "polynomialfeatures__degree": [2, 3],
            "ridge__alpha": loguniform(1e-4, 1e4),
        },
    ),
    "mlp": (
        make_pipeline(build_preprocessor(), MLPRegressor(random_state=SEED, early_stopping=True, max_iter=1000)),
        {
            "mlpregressor__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "mlpregressor__activation": ["relu", "tanh"],
            "mlpregressor__alpha": loguniform(1e-5, 1),
            "mlpregressor__learning_rate_init": loguniform(1e-4, 1e-2),
            "mlpregressor__batch_size": [32, 64, 128],
        },
    ),
    "hist_gbm": (
        make_pipeline(build_preprocessor(), HistGradientBoostingRegressor(random_state=SEED)),
        {
            "histgradientboostingregressor__learning_rate": loguniform(0.01, 0.2),
            "histgradientboostingregressor__max_iter": randint(100, 800),
            "histgradientboostingregressor__max_leaf_nodes": randint(7, 63),
            "histgradientboostingregressor__min_samples_leaf": randint(10, 80),
            "histgradientboostingregressor__l2_regularization": loguniform(1e-3, 10),
        },
    ),
    "spline": (
        make_pipeline(build_preprocessor(), SplineTransformer(), StandardScaler(), Ridge()),
        {
            "splinetransformer__n_knots": randint(3, 9),
            "splinetransformer__degree": [2, 3],
            "ridge__alpha": loguniform(1e-3, 1e3),
        },
    ),
}

best = None
for name, (pipeline, params) in SEARCHES.items():
    search = RandomizedSearchCV(pipeline, params, n_iter=60, cv=CV, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(X, y)
    print(name, -search.best_score_, search.best_params_)

    if best is None or search.best_score_ > best.best_score_:
        best, best_name = search, name

pred = best.predict(X_test).clip(0, 100)
pd.DataFrame({"id": test_ids, TARGET: pred.round(2)}).to_csv(DATA / "submission.csv", index=False)
print("saved submission.csv using", best_name)