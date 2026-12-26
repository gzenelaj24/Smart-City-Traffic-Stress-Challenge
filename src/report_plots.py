"""Predicted vs actual, residual and loss-curve plots for the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import VotingRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline

from preprocess import CV, ROOT, SEED, build_preprocessor, load_data


def mlp(seed):
    return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                        max_iter=500, random_state=seed)


def save(name, title, xlabel, ylabel):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / f"{name}.png", dpi=150)
    plt.close()


X, y, _, _ = load_data()
(ROOT / "figures").mkdir(exist_ok=True)

# each row is predicted by a model that did not train on it
model = make_pipeline(build_preprocessor(), VotingRegressor([(f"mlp{i}", mlp(SEED + i)) for i in range(5)]))
pred = cross_val_predict(model, X, y, cv=CV, n_jobs=-1)

plt.scatter(y, pred, s=3, alpha=0.15)
plt.plot([0, 100], [0, 100], color="black", linewidth=1)
save("predicted_vs_actual", "Predicted vs actual stress", "actual", "predicted")

plt.scatter(pred, y - pred, s=3, alpha=0.15)
plt.axhline(0, color="black", linewidth=1)
save("residuals", "Residuals", "predicted", "actual - predicted")

single = mlp(SEED).fit(build_preprocessor().fit_transform(X), y)
plt.plot(single.loss_curve_)
plt.yscale("log")
save("loss_curve", "MLP training loss", "epoch", "training loss (log scale)")
print("saved 3 plots in figures/")