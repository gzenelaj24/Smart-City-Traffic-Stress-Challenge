from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline

from preprocess import CV, SEED, build_preprocessor, load_data

X, y, _, _ = load_data()
pipeline = make_pipeline(build_preprocessor(), HistGradientBoostingRegressor(random_state=SEED))

params = {
    "histgradientboostingregressor__learning_rate": loguniform(0.01, 0.2),
    "histgradientboostingregressor__max_iter": randint(100, 800),
    "histgradientboostingregressor__max_leaf_nodes": randint(15, 63),
}

search = RandomizedSearchCV(pipeline, params, n_iter=30, cv=CV, random_state=SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
search.fit(X, y)
print(-search.best_score_, search.best_params_)