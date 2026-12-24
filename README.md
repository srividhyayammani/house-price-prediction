# California House Price Prediction

A regression project that trains a Linear Regression model on the California housing dataset and serves predictions through Streamlit.

## What this project demonstrates

- Data loading and target validation with pandas.
- Train/test split with a fixed random seed.
- Numeric imputation and standardisation.
- Categorical imputation and one-hot encoding.
- A scikit-learn Pipeline that keeps preprocessing and the estimator together.
- Evaluation with MAE, RMSE and R².
- A Streamlit interface that loads the saved pipeline and handles unseen categories safely.

## Project files

| File | Description |
|---|---|
| `housing.csv` | Training dataset |
| `train_model.py` | Preprocessing, training, evaluation and model export |
| `app.py` | Streamlit prediction interface |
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

The training script prints test MAE, RMSE and R² for the current dataset split. Run it locally to obtain the actual metrics; no score is hard-coded in this README.

## Method

The target is `median_house_value`. The remaining columns are separated into numeric and categorical features automatically. Missing numeric values are median-imputed and scaled; missing categorical values are filled with the most frequent category and one-hot encoded. The full fitted pipeline is saved as `house_price_model.joblib`, so the app applies exactly the same transformations used during training.

## Important notes

- The dataset is used for educational modelling and may not represent current market prices.
- Predictions are estimates and should not be used as formal property valuations.
- Retrain the model whenever the dataset or feature schema changes.
- The generated model file is created by `train_model.py`; do not rely on a stale pickle from an earlier training workflow.

## Author

Srividhya Yammani
