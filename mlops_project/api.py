"""Serve the saved Airbnb price Pipeline without training or reading S3."""

from __future__ import annotations

import math
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .data import FEATURES, NUMERIC_FEATURES


class ListingFeatures(BaseModel):
    """Ten raw features; use null for a missing value, keeping every key."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "latitude": 51.5074,
                "longitude": -0.1278,
                "accommodates": 2,
                "bathrooms": 1,
                "bedrooms": 1,
                "beds": 1,
                "minimum_nights": 2,
                "neighbourhood_cleansed": "Westminster",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt",
            }
        },
    )

    latitude: float | None = Field(ge=-90, le=90)
    longitude: float | None = Field(ge=-180, le=180)
    accommodates: float | None = Field(ge=1)
    bathrooms: float | None = Field(ge=0)
    bedrooms: float | None = Field(ge=0)
    beds: float | None = Field(ge=0)
    minimum_nights: float | None = Field(ge=1)
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


class PricePrediction(BaseModel):
    """Predicted price in GBP; the fixed Ridge model may return negatives."""

    model_config = ConfigDict(allow_inf_nan=False)
    price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load one fitted Pipeline before accepting requests."""
    try:
        model_path = Path(os.environ.get("MODEL_PATH", "models/model.pkl"))
        with model_path.open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, Pipeline):
            raise TypeError("Expected a sklearn Pipeline")
        check_is_fitted(model)
        if list(model.feature_names_in_) != FEATURES:
            raise ValueError("Unexpected input features")
    except Exception:
        raise RuntimeError("Could not load the fitted price Pipeline") from None

    app.state.model = model
    try:
        yield
    finally:
        del app.state.model


# Native telemetry is optional and disabled for this service.
app = FastAPI(
    title="Airbnb London price prediction",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Return validation errors without echoing input or non-finite numbers."""
    detail = [
        {"type": item["type"], "loc": item["loc"], "msg": item["msg"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.post("/predict", response_model=PricePrediction)
def predict(features: ListingFeatures, request: Request) -> PricePrediction:
    """Apply the loaded Pipeline to one listing and return its price in GBP."""
    frame = pd.DataFrame([features.model_dump()], columns=FEATURES)
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
    try:
        predictions = request.app.state.model.predict(frame)
        if predictions.shape != (1,):
            raise ValueError("Expected one price")
        price = float(predictions[0])
        if not math.isfinite(price):
            raise ValueError("Expected a finite price")
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed") from None
    return PricePrediction(price_gbp=price)
