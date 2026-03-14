from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys
import os

# Ensure src module can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import Predictor

app = FastAPI(
    title="House Price Prediction API",
    description="An MLOps production-ready API for predicting California house prices using XGBoost.",
    version="1.0.0"
)

# Pydantic schema for validation
class HouseFeatures(BaseModel):
    MedInc: float = Field(..., description="Median income in block group")
    HouseAge: float = Field(..., description="Median house age in block group")
    AveRooms: float = Field(..., description="Average number of rooms per household")
    AveBedrms: float = Field(..., description="Average number of bedrooms per household")
    Population: float = Field(..., description="Block group population")
    AveOccup: float = Field(..., description="Average number of household members")
    Latitude: float = Field(..., description="Block group latitude")
    Longitude: float = Field(..., description="Block group longitude")

    class Config:
        schema_extra = {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984127,
                "AveBedrms": 1.02381,
                "Population": 322.0,
                "AveOccup": 2.555556,
                "Latitude": 37.88,
                "Longitude": -122.23
            }
        }

# Global predictor instance
predictor = None

@app.on_event("startup")
def load_model():
    global predictor
    try:
        predictor = Predictor()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load user model. Did you run train.py first? Error: {e}")

@app.get("/")
def home():
    return {
        "message": "Welcome to the House Price Prediction API",
        "docs_url": "/docs",
        "health": "ok" if predictor else "model_missing"
    }

@app.post("/predict")
def predict(features: HouseFeatures):
    if not predictor:
        raise HTTPException(
            status_code=503, 
            detail="Model is not loaded on the server. Please train the model first."
        )
    
    try:
        data_dict = features.dict()
        prediction = predictor.predict(data_dict)
        return {
            "status": "success",
            "prediction": prediction,
            "units": "100,000s of dollars (USD)",
            "estimated_price_usd": prediction * 100000 
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")
