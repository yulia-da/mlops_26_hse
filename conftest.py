import numpy as np
import pandas as pd
import pytest
from airbnb_model import FEATURES, build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame([
        {
            "listing_id": i // 2 + 1,
            "latitude": 51.5 + i * 0.001,
            "longitude": -0.15,
            "accommodates": i % 4 + 1,
            "bathrooms": np.nan if i == 0 else 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 2.0,
            "neighbourhood_cleansed": "Camden" if i % 2 else "Westminster",
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt",
            "price": 80.0 + i * 15,
        }
        for i in range(12)
    ])


@pytest.fixture
def fitted_pipeline(listings):
    pipeline = build_pipeline(n_estimators=3, max_depth=3, min_samples_leaf=1, n_jobs=1)
    return pipeline.fit(listings[FEATURES], listings["price"])
