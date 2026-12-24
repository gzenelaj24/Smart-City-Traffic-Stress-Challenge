import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocess import ROOT, load_data

ORDER = {"driver_experience_level": ["Beginner", "Intermediate", "Expert"],
         "weather_condition": ["Clear", "Rainy", "Foggy", "Hot"]}

X, y, _, _ = load_data()
out = ROOT / "figures"
out.mkdir(exist_ok=True)

for col in X.columns:
    plt.figure(figsize=(5, 3.4))
    if col in ORDER:
        y.groupby(X[col]).mean().reindex(ORDER[col]).plot(kind="bar", rot=0)
    else:
        groups = pd.qcut(X[col], 20, duplicates="drop")
        plt.plot(X[col].groupby(groups, observed=True).mean(),
                 y.groupby(groups, observed=True).mean(), marker="o")
    plt.title(col)
    plt.xlabel(col)
    plt.ylabel("mean stress")
    plt.tight_layout()
    plt.savefig(out / f"{col}.png", dpi=150)
    plt.close()