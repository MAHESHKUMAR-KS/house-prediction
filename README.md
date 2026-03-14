# MLOps House Price Prediction

A production-ready End-to-End Machine Learning project to predict California House Prices based on area characteristics, including standard MLOps tracking and deployment configurations.

## Features
- **Machine Learning**: Scikit-Learn preprocessing, XGBoost algorithm, RMSE/R2 metrics
- **Experiment Tracking**: MLflow for local training tracking and model registry
- **API service**: High-performance FastAPI application
- **Containerization**: Docker configuration ready for deployment
- **Cloud Deploy**: Configuration pre-set for `Railway`

---

## 📂 Project Structure
```text
house-price-prediction/
│
├── data/               # Raw csv files downloaded during train
├── notebooks/          # Exploratory notebooks (if any)
├── src/   
│   ├── train.py        # Model training and MLflow integration 
│   ├── predict.py      # Load model and format predictions
│   └── utils.py        # Data loading and feature engineering helper
│
├── models/             # Directory where trained .pkl items save locally
├── app.py              # FastAPI app exposing `/predict`
├── requirements.txt    # Python deps
├── Dockerfile          # Configuration for App container image
├── railway.json        # Railway app deployment configs
├── .dockerignore       
├── .gitignore          
└── README.md           # Instructions
```

---

## 🚀 Local Setup & Training

### 1. Initialize Git (if not done)
```bash
git init
git add .
git commit -m "Initial commit"
```

### 2. Environment & Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# MacOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Model Training
Run the training script to fetch data, preprocess, train the XGBoost model, log metrics, and save output locally to `models/`.
```bash
python src/train.py
```

### 4. MLflow Experiment Tracking
The training script will create a local SQLite MLflow backend (`mlflow.db`) and an `mlruns/` directory. View metrics and registered models by running:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
*Open `http://localhost:5000` in your browser.*

### 5. Start API locally
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Browse API spec: `http://localhost:8000/docs`

---

## 🐳 Docker Containerization

Make sure your model has been trained locally (`models/model.pkl` and `models/scaler.pkl` should exist), as Docker will copy these files at build time for inference.

**1. Build the Docker Image**
```bash
docker build -t mlops-project .
```

**2. Run the Docker Container**
```bash
docker run -p 8000:8000 mlops-project
```
The API is now running isolated in docker precisely mirroring production setup!

---

## ☁️ Deployment instructions (Railway)

**1. Using GitHub**
1. Create a repository on GitHub (e.g. `mlops-project`).
2. Push your code, importantly including the pre-trained `models/` artifacts so Railway has them on build:
```bash
# Add models to git temporarily OR remove the local models/ from your .gitignore if you want to push pre-trained binaries.
# In a robust production environment, you would use persistent volumes or download them from a cloud bucket on runtime, but for this simpler setup:
git add .
git commit -m "Prepare deployment"
git branch -M main
git remote add origin https://github.com/yourusername/reponame.git
git push -u origin main
```

**2. Deploy to Railway**
1. Go to [https://railway.app](https://railway.app), login, create a new project.
2. Select **"Deploy from GitHub repo"** and select the repo.
3. Railway will read the `railway.json` and `Dockerfile`, automatically build, configure the environment, and spin up.
4. Go to the project settings, click **Generate Domain**, and wait for deployment success.

---

## 🔥 Make a Request (cURL & Postman)

Once the application is running (e.g., at `http://localhost:8000` or on your Railway URL), here is how to call the `/predict` endpoint:

### Option 1: cURL
```bash
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.984127,
  "AveBedrms": 1.02381,
  "Population": 322.0,
  "AveOccup": 2.555556,
  "Latitude": 37.88,
  "Longitude": -122.23
}'
```

### Option 2: Postman
1. **Method**: `POST`
2. **URL**: `http://localhost:8000/predict`
3. **Headers**: `Content-Type: application/json`
4. **Body** (Raw/JSON):
```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.984127,
  "AveBedrms": 1.02381,
  "Population": 322.0,
  "AveOccup": 2.555556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

**Example Response**:
```json
{
  "status": "success",
  "prediction": 4.15392,
  "units": "100,000s of dollars (USD)",
  "estimated_price_usd": 415392.0
}
```
