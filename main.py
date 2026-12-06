import pickle
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from agent.prediction_utils import build_model_input
from schema import PredictionRequest, PredictionResponse

MODELS_DIR = Path(__file__).parent / "models"

# Filled once at startup by lifespan(); endpoints read from it.
artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in ("calorie_predictor", "scaler", "encoders"):
        with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
            artifacts[name] = pickle.load(f)
    yield
    artifacts.clear()


app = FastAPI(title="Calorie Predictor", lifespan=lifespan)

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    encoder = artifacts["encoders"]
    scaler = artifacts["scaler"]
    model = artifacts["calorie_predictor"]

    input_df = build_model_input(dict(request), encoder)
    scaled_df = scaler.transform(input_df)
    prediction = float(model.predict(scaled_df)[0])

    return PredictionResponse(predicted_calories=prediction)
