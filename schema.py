from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    Age: int = Field(ge=18, le= 60, description="Age")
    Gender: Literal["Male", "Female"]
    Weight_kg: float = Field(ge=35, le=140, description="Person's Weight")
    Height_m: float = Field(ge=1.45, le=2.05, description="Person's Height")
    Session_Duration_hours: float = Field(ge=.5, le=2.5, description="Session Duration")
    Experience_Level: int = Field(ge=1, le=3, description="Experience Level")
    Workout_Frequency_days_per_week: int = Field(ge=0, le=7, description="Workout Frequency")
    Workout_Type: Literal["Cardio", "HIIT", "Strength", "Yoga"]

class PredictionResponse(BaseModel):
    predicted_calories: float
