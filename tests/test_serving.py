import pytest
from fastapi.testclient import TestClient

from main import app

VALID_PAYLOAD = {
    "Age": 30,
    "Gender": "Male",
    "Weight_kg": 75.0,
    "Height_m": 1.78,
    "Session_Duration_hours": 1.0,
    "Workout_Type": "Strength",
    "Experience_Level": 2,
    "Workout_Frequency_days_per_week": 4,
}


@pytest.fixture(scope="module")
def client():
    # The `with` block runs the app's lifespan, which loads the model files.
    with TestClient(app) as c:
        yield c


def test_predict_returns_a_number(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert isinstance(response.json()["predicted_calories"], float)
