FROM python:3.11-slim

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY main.py schema.py ./
COPY agent/__init__.py agent/prediction_utils.py ./agent/
COPY models/calorie_predictor.pkl models/scaler.pkl models/encoders.pkl ./models/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
