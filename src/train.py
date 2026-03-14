import mlflow
import mlflow.xgboost
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from utils import load_and_prep_data
import os
import joblib

def train_model():
    """
    Trains an XGBoost regression model and tracks metrics/params via MLflow.
    """
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_prep_data()

    # Configure MLflow
    # Using local sqlite DB for tracking
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("house-price-prediction")

    # Start MLflow run
    with mlflow.start_run() as run:
        print(f"Starting MLflow run: {run.info.run_id}")
        
        # Hyperparameters
        params = {
            "objective": "reg:squarederror",
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "random_state": 42
        }

        # Log parameters
        mlflow.log_params(params)

        # Initialize and train model
        print("Training XGBoost Regressor...")
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)

        # Predict
        print("Evaluating model...")
        y_pred = model.predict(X_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)
        
        # Save model locally as fallback and for standard Docker packing
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/model.pkl")
        print("Local model saved to models/model.pkl")

        # Log model to MLflow and register it
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="model",
            registered_model_name="HousePriceXGBoost"
        )

        print(f"Model trained successfully. MSE: {mse:.4f}, R2: {r2:.4f}")
        print("You can view MLflow UI by running: mlflow ui --backend-store-uri sqlite:///mlflow.db")

if __name__ == "__main__":
    train_model()
