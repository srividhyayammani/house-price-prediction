import numpy as np
import pandas as pd
import pytest

from train_model import TARGET, build_model, prepare_dataset, train_and_evaluate


@pytest.fixture
def sample_housing_data():
    rows = 30
    return pd.DataFrame({
        "median_income": np.linspace(1.0, 8.0, rows),
        "total_rooms": np.arange(100, 100 + rows),
        "ocean_proximity": ["INLAND", "NEAR BAY", "<1H OCEAN"] * 10,
        TARGET: np.linspace(50000, 300000, rows),
    })


def test_prepare_dataset_separates_numeric_and_categorical(sample_housing_data):
    X, y, numeric, categorical = prepare_dataset(sample_housing_data)
    assert TARGET not in X.columns
    assert len(y) == len(sample_housing_data)
    assert "median_income" in numeric
    assert "ocean_proximity" in categorical


def test_prepare_dataset_coerces_invalid_targets_and_rejects_empty_target():
    frame = pd.DataFrame({"feature": [1, 2, 3], TARGET: [100, "bad", None]})
    X, y, _, _ = prepare_dataset(frame)
    assert len(X) == 1
    assert y.tolist() == [100]
    with pytest.raises(ValueError, match="no valid numeric values"):
        prepare_dataset(pd.DataFrame({"feature": [1, 2], TARGET: ["bad", None]}))


def test_pipeline_handles_missing_values_and_unseen_categories(sample_housing_data):
    data = sample_housing_data.copy()
    data.loc[0, "median_income"] = np.nan
    data.loc[1, "ocean_proximity"] = None
    X, y, numeric, categorical = prepare_dataset(data)
    model = build_model(numeric, categorical)
    model.fit(X.iloc[:-2], y.iloc[:-2])
    prediction = model.predict(pd.DataFrame({
        "median_income": [4.2],
        "total_rooms": [250],
        "ocean_proximity": ["NEW CATEGORY"],
    }))
    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])


def test_training_returns_baseline_and_model_metrics(sample_housing_data):
    model, metrics = train_and_evaluate(sample_housing_data)
    assert hasattr(model, "predict")
    assert set(metrics) == {"baseline", "model"}
    for result in metrics.values():
        assert set(result) == {"mae", "rmse", "r2"}
        assert np.isfinite(list(result.values())).all()


def test_training_rejects_too_few_rows(sample_housing_data):
    with pytest.raises(ValueError, match="At least five valid rows"):
        train_and_evaluate(sample_housing_data.head(4))



def test_returned_model_is_refitted_on_all_valid_rows(sample_housing_data):
    model, _ = train_and_evaluate(sample_housing_data)
    X, y, _, _ = prepare_dataset(sample_housing_data)
    # The final artifact must be fitted with the complete labelled dataset.
    fitted_preprocessor = model.named_steps["preprocessing"]
    numeric_pipeline = fitted_preprocessor.named_transformers_["numeric"]
    expected_median = X["median_income"].median()
    assert numeric_pipeline.named_steps["imputer"].statistics_[0] == pytest.approx(expected_median)
