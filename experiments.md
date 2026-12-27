| Experiment | Settings | CV RMSE | Kaggle |
|---|---|---|---|
| Baseline MLP | settings in train.py | 4.888 | 4.88390 |
| Gradient boosting search | learning_rate=0.039, max_iter=373, max_leaf_nodes=18 | 4.921 | not submitted |
| MLP search, 30 trials | alpha=0.000331, hidden_layer_sizes=64, learning_rate_init=0.000329| 4.875 | not submitted |
| Polynomial Ridge s~~~~earch, 60 trials | degree=2, alpha=71.8 | 4.865 | 4.86401 |