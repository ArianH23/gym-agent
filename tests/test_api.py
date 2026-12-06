import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    # The `with` block runs the app's lifespan, which loads the model files.
    with TestClient(app) as c:
        yield c


def test_health_returns_ok_when_artifacts_are_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_expected_value(client):
    base = {
        "Age": 20,
        "Gender": "Male",
        "Weight_kg": 70,
        "Height_m": 1.75,
        "Session_Duration_hours": 1,
        "Workout_Type": "Cardio",
        "Experience_Level": 2,
        "Workout_Frequency_days_per_week": 2,
    }
    response = client.post("/predict", json=base)
    assert response.status_code == 200
    # Exact float values are fragile: library versions, platforms and retraining all
    # shift the low digits (or more). abs=1 absorbs numeric noise but still catches a
    # broken pipeline. After a retrain, update 959.64 to the new prediction.
    assert response.json()["predicted_calories"] == pytest.approx(959.64, abs=1)


def test_predict_rejects_lowercase_gender(client):
    base = {
        "Age": 20,
        "Gender": "male",
        "Weight_kg": 70,
        "Height_m": 1.75,
        "Session_Duration_hours": 1,
        "Workout_Type": "Cardio",
        "Experience_Level": 2,
        "Workout_Frequency_days_per_week": 2,
    }
    response = client.post("/predict", json=base)
    assert response.status_code == 422


def test_predict_rejects_out_of_range_age(client):
    base = {
        "Age": 17,
        "Gender": "Male",
        "Weight_kg": 70,
        "Height_m": 1.75,
        "Session_Duration_hours": 1,
        "Workout_Type": "Cardio",
        "Experience_Level": 2,
        "Workout_Frequency_days_per_week": 2,
    }
    response = client.post("/predict", json=base)
    assert response.status_code == 422
