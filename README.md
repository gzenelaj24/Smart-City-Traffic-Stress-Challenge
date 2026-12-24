# Smart City Traffic Stress Challenge

Term project for **CEN 352 – Artificial Intelligence**, Epoka University (2026–2027).

We predict a driver's `stress_index` (0–100) from traffic, environment and driver features. It is a regression problem, evaluated with RMSE (lower is better).

## Team

| Member | Role |
|---|---|
| Genti Zenelaj | Data exploration and preprocessing |
| Bjorni Pasha | Modelling and Kaggle experiments |
| Henea Dajko | Streamlit app and deployment |

## Project structure

```
src/baseline.py     Model comparison and submission file
data/               Competition CSVs (not included in the repo)
requirements.txt    Python dependencies
```

## Setup

1. Clone the repository.
2. Install the dependencies: `pip install -r requirements.txt`
3. Download the competition data from Kaggle and put `train.csv` and `test.csv` in `data/`.
4. Run: `python src/baseline.py`

The script prints the cross-validation scores and saves `data/submission.csv`.

## Current results (5-fold cross-validation)

| Model | RMSE |
|---|---|
| Ridge | 5.237 |
| Random Forest | 5.013 |
| Histogram gradient boosting | 4.929 |
| MLP | 4.888 |

## Streamlit app

Coming soon.

## Data

The data is synthetic and does not describe real people or real traffic records.
