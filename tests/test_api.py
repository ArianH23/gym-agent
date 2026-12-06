import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_returns_ok_when_artifacts_are_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predictions(client):
    base = {"Age": 20, "Gender": "Male", "Weight_kg": 70,"Height_m": 1.75,  "Session_Duration_hours": 1 , "Workout_Type": "Cardio","Experience_Level": 2, "Workout_Frequency_days_per_week": 2}
    response = client.post("/predict", json=base)
    assert response.status_code == 200
    assert response.json()["predicted_calories"] == pytest.approx(959.64, abs=0.01)