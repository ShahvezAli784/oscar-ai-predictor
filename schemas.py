"""Pydantic models for FastAPI request validation and response formatting."""
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    imdb_score: float = Field(..., ge=0, le=10, example=8.1, description="IMDb rating (0-10)")
    budget: float = Field(..., gt=0, example=150000000, description="Production budget in USD")
    duration: int = Field(..., gt=0, example=148, description="Runtime in minutes")
    title_year: int = Field(..., ge=1900, le=2100, example=2023, description="Release year")
    genre: str = Field(..., example="Drama", description="Primary genre, e.g. Drama, Action")
    country: str = Field(..., example="USA", description="Country of production")

    class Config:
        json_schema_extra = {
            "example": {
                "imdb_score": 8.1,
                "budget": 150000000,
                "duration": 148,
                "title_year": 2023,
                "genre": "Drama",
                "country": "USA",
            }
        }


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = predicted Oscar winner, 0 = not predicted")
    winner_probability: float = Field(..., description="Predicted probability of winning (%)")
    message: str


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
