import numpy as np
from airbnb_model import FEATURES, save_pipeline, load_pipeline


def test_transforms_and_predictions(fitted_pipeline, listings):
    x = listings[FEATURES].copy()
    x.loc[x.index[0], "neighbourhood_cleansed"] = "Unseen area"
    x.loc[x.index[1], "beds"] = np.nan
    transformed = fitted_pipeline.named_steps["preprocess"].transform(x)
    predictions = fitted_pipeline.predict(x)
    assert transformed.shape[0] == len(x)
    assert np.isfinite(transformed).all()
    assert predictions.shape == (len(x),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_save_and_load(fitted_pipeline, listings, tmp_path):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    restored = load_pipeline(path)
    x = listings[FEATURES]
    np.testing.assert_allclose(restored.predict(x), fitted_pipeline.predict(x))
