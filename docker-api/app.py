"""FastAPI для прогноза цены ночи."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import pickle

from fastapi import FastAPI, Request
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: FiniteFloat | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    predicted_price: float
    currency: str = "GBP"


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "/artifacts/model.pkl"))
    with model_path.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb London Price API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(listing: ListingInput, request: Request) -> PredictionOutput:
    row = pd.DataFrame([listing.model_dump()])
    price = request.app.state.model.predict(row)[0]
    return PredictionOutput(predicted_price=round(float(price), 2))
