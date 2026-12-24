from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(title="House Price Prediction API")

BASE_DIR = Path(__file__).resolve().parents[2]

model_path = BASE_DIR / "models" / "house_price_model.joblib"

model = joblib.load(model_path)

class HouseFeatures(BaseModel):
    bedrooms: float
    bathrooms: float
    sqft_living: int
    sqft_lot: int
    floors: float
    waterfront: int
    view: int
    condition: int
    yr_built: int
    yr_renovated: int
    city: str
    statezip: str

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

@app.post("/predict")
def predict_price(house: HouseFeatures):

    input_data = pd.DataFrame([house.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_price": round(float(prediction[0]), 2)
    }
