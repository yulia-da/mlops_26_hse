import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app import app
from airbnb_model import save_pipeline


def test_predict(fitted_pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    payload = json.loads((Path(__file__).resolve().parents[1]/ "docker-api/examples/request.json").read_text())
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        expected = round(float(fitted_pipeline.predict(pd.DataFrame([payload]))[0]), 2)
        assert response.json() == {"predicted_price": expected, "currency": "GBP"}
        assert client.post("/predict", json={**payload, "accommodates": 0}).status_code == 422
