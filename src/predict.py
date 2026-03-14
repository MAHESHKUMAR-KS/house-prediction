import joblib
import pandas as pd
import os

class Predictor:
    """
    A class to load the trained model and scaler, and make predictions.
    """
    def __init__(self, model_path="models/model.pkl", scaler_path="models/scaler.pkl"):
        # Resolve path regardless of where it's being executed from
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        resolved_model_path = os.path.join(base_dir, model_path)
        resolved_scaler_path = os.path.join(base_dir, scaler_path)
        
        if not os.path.exists(resolved_model_path) or not os.path.exists(resolved_scaler_path):
            raise FileNotFoundError(f"Model or scaler not found. Please run train.py first.")
            
        self.model = joblib.load(resolved_model_path)
        self.scaler = joblib.load(resolved_scaler_path)

    def predict(self, input_data: dict) -> float:
        """
        Takes raw input features, scales them, adds engineered features, and returns prediction.
        """
        df = pd.DataFrame([input_data])
        
        # Apply the same feature engineering as training
        if "AveRooms" in df.columns and "AveOccup" in df.columns:
            df["RoomsPerHousehold"] = df["AveRooms"] / df["AveOccup"]
            
        # Ensure column order matches training data
        expected_cols = self.scaler.feature_names_in_ if hasattr(self.scaler, 'feature_names_in_') else df.columns
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0.0 # Default fallback
        df = df[expected_cols]
        
        # Scale
        df_scaled = pd.DataFrame(self.scaler.transform(df), columns=df.columns)
        
        # Predict
        prediction = self.model.predict(df_scaled)
        
        return float(prediction[0])
