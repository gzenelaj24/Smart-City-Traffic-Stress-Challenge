from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor

from preprocess import CV, SEED, build_preprocessor, load_data

X, y, _, _ = load_data()
pipeline = make_pipeline(build_preprocessor(), MLPRegressor(random_state=SEED, early_stopping=True, max_iter=500))

params = {
    "mlpregressor__hidden_layer_sizes": [(64,), (64, 32)],
    "mlpregressor__alpha": loguniform(0.0001, 0.1),
    "mlpregressor__learning_rate_init": loguniform(0.0001, 0.01),
}

search = RandomizedSearchCV(pipeline, params, n_iter=30, cv=CV, random_state=SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
search.fit(X, y)
print(-search.best_score_, search.best_params_)