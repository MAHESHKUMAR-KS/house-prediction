import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_and_prep_data(test_size=0.2, random_state=42):
    """
    Loads California housing data, performs basic feature engineering,
    splits the dataset, and scales the features.
    """
    print("Loading California Housing dataset...")
    california = fetch_california_housing(as_frame=True)
    df = california.frame
    
    # Save a copy to the data directory for demonstration
    os.makedirs("data", exist_ok=True)
    data_path = "data/housing.csv"
    if not os.path.exists(data_path):
        df.to_csv(data_path, index=False)
        print(f"Data saved to {data_path}")
    
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    
    # Feature engineering: Add Rooms per Household
    X["RoomsPerHousehold"] = X["AveRooms"] / X["AveOccup"]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Preprocessing: Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Save the scaler for inference
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to models/scaler.pkl")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    # Test execution
    load_and_prep_data()
