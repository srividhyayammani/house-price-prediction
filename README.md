# California House Price Prediction

A regression project that trains a Linear Regression model on the California housing dataset and serves predictions through Streamlit.

## What this project demonstrates

- Data loading and target validation with pandas.
- Reproducible train/test split with a fixed random seed.
- Numeric imputation and standardisation.
- Categorical imputation and one-hot encoding.
- A scikit-learn Pipeline that keeps preprocessing and the estimator together, preventing preprocessing leakage from the held-out test set.
- Comparison against a simple median-prediction baseline.
- Evaluation with MAE, RMSE and R².
- A Streamlit interface that loads the saved pipeline and handles unseen categories safely.
- Unit tests for data validation, missing values, unseen categories and model evaluation.

## Project files

| File | Description |
|---|---|
| `housing.csv` | California housing training dataset |
| `train_model.py` | Data validation, preprocessing, baseline comparison, training and model export |
| `app.py` | Streamlit prediction interface |
| `tests/` | Automated tests using a small synthetic fixture |
| `.github/workflows/ci.yml` | GitHub Actions syntax and test checks |
| `requirements.txt` | Python dependencies |
| `house_price_model.joblib` | Generated pipeline after training (not required in source control) |

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The training script prints MAE, RMSE and R² for both a median baseline and the Linear Regression pipeline on the held-out test split. Run it locally to obtain the actual dataset metrics; no score is hard-coded in this README.

## Tests

```bash
python -m pip install -r requirements.txt pytest
pytest -q
```

GitHub Actions runs Python syntax checks and unit tests on pushes to the portfolio branch and pull requests targeting `main`.

## Method

The target is `median_house_value`. The remaining columns are separated into numeric and categorical features automatically. Numeric values are median-imputed and scaled; categorical values are filled with the most frequent category and one-hot encoded. The preprocessing steps are fitted only on the training partition because they live inside the scikit-learn Pipeline. The complete fitted pipeline is saved as `house_price_model.joblib`, so the app applies the same transformations used during training.

## Important notes

- The dataset is used for educational modelling and may not represent current market prices.
- Predictions are estimates and should not be used as formal property valuations.
- The baseline comparison is included to make model performance easier to interpret; a regression model should not be judged by its metrics in isolation.
- Retrain the model whenever the dataset or feature schema changes.
- The generated model file is created by `train_model.py`; do not rely on a stale model artifact from an earlier training workflow.

## Author

Srividhya Yammani
