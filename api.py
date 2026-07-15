"""FastAPI inference service for the Oscar Winner Prediction model.

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""
import sys

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from schemas import PredictionRequest, PredictionResponse, HealthResponse
from src.oscar_predictor.pipeline.prediction_pipeline import (
    PredictionPipeline,
    PredictionInput,
)
from src.oscar_predictor.logger import get_logger
from src.oscar_predictor.exception import CustomException

logger = get_logger(__name__)

app = FastAPI(
    title="Oscar Winner Prediction API",
    description="Predicts the probability of a movie winning an Oscar based on its metadata.",
    version="1.0.0",
)

pipeline: PredictionPipeline | None = None


@app.on_event("startup")
def load_pipeline() -> None:
    global pipeline
    try:
        pipeline = PredictionPipeline()
        logger.info("Model artifacts loaded successfully at startup")
    except Exception as e:
        logger.error(f"Failed to load model artifacts at startup: {e}")
        pipeline = None


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    return HealthResponse(status="ok", model_loaded=pipeline is not None)


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: PredictionRequest):
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train the model first by running 'python main.py'.",
        )
    try:
        input_data = PredictionInput(
            imdb_score=request.imdb_score,
            budget=request.budget,
            duration=request.duration,
            title_year=request.title_year,
            genre=request.genre,
            country=request.country,
        )
        result = pipeline.predict(input_data)
        message = (
            "This movie is predicted to be an Oscar winner."
            if result["prediction"] == 1
            else "This movie is not predicted to win an Oscar."
        )
        return PredictionResponse(
            prediction=result["prediction"],
            winner_probability=result["winner_probability"],
            message=message,
        )
    except CustomException as e:
        logger.error(str(e))
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during prediction: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
