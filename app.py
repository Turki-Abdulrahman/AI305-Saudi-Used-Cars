"""AI305 inference service. Start with python -m uvicorn app:app."""
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

app = FastAPI(title="AI305 Saudi used cars", version="1.0")
MODELS = Path(__file__).resolve().parent / "models"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Gear = Literal["Automatic", "Manual"]


class Vehicle(BaseModel):
    """Only information available before predicting the transmission."""
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    Make: Text
    Type: Text
    Year: int = Field(ge=1936, le=2022, description="Model year within the original CSV range")
    Mileage: int = Field(ge=0, description="Odometer reading in km")
    Engine_Size: float | None = Field(default=None, gt=0, description="Litres")
    Origin: Literal["Saudi", "Gulf Arabic", "Other"] | None = None
    Color: Text
    Fuel_Type: Literal["Gas", "Diesel", "Hybrid"]
    Region: Text
    Options: Literal["Standard", "Semi Full", "Full"] | None = None


class PriceInput(Vehicle):
    Gear_Type: Gear | None = None


def load_pipeline(filename, schema):
    # Load trusted project artifacts once. Detect incompatible exports at startup.
    model = joblib.load(MODELS / filename)
    if set(model.feature_names_in_) != set(schema.model_fields):
        raise RuntimeError(f"Unexpected inputs in {filename}")
    return model


price = load_pipeline("AI305_Price_SVR.joblib", PriceInput)
gear = load_pipeline("AI305_Gear_Type_MLP.joblib", Vehicle)
if set(gear.classes_) != {"Automatic", "Manual"}:
    raise RuntimeError("Unexpected transmission labels")


def predict(model, vehicle):
    # Restore training missing values and the exact column order for this pipeline.
    row = {k: np.nan if v is None else v for k, v in vehicle.model_dump().items()}
    frame = pd.DataFrame([row], columns=model.feature_names_in_)
    return model.predict(frame)[0]


@app.post("/predict/price")
def predict_price(vehicle: PriceInput) -> dict[str, float]:
    """Estimate the advertised price. The fitted pipeline reverses target scaling."""
    sar = float(predict(price, vehicle))
    if not np.isfinite(sar) or sar <= 0:
        raise HTTPException(422, "No usable positive price estimate for this vehicle.")
    return {"price_sar": round(sar, 2)}


@app.post("/predict/gear")
def predict_gear(vehicle: Vehicle) -> dict[str, Gear]:
    """Estimate the transmission independently of the price model."""
    return {"gear_type": str(predict(gear, vehicle))}
