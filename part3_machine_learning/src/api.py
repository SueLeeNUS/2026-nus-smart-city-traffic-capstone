"""FastAPI mock: serves the production regressor. Thin wrapper; the logic lives in src/serving.py.

Run locally (from part3_machine_learning/, after `python run_all.py` has saved the models):
  pip install fastapi uvicorn
  uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser, or send a request:
  curl -X POST http://127.0.0.1:8000/predict/volume -H "Content-Type: application/json" \
       -d '{"datetime": "2018-03-14 16:00:00", "temp": 280.0, "weather_main": "Clear"}'
"""
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.serving import load_regressor, predict_volume

logger = logging.getLogger(__name__)

app = FastAPI(title="Smart City Traffic Volume API", version="1.0.0")
_model = None


class PredictRequest(BaseModel):
    datetime: str
    temp: float
    weather_main: str = "Clear"
    rain_1h: float = 0.0
    snow_1h: float = 0.0
    clouds_all: int = 40
    holiday: str = "No Holiday"


@app.get("/health")
def health():
    logger.info("GET /health")
    return {"status": "ok", "model": "random_forest_regressor v1.0.0"}


@app.post("/predict/volume")
def predict(req: PredictRequest):
    global _model
    payload = req.model_dump()
    logger.info("POST /predict/volume with %s", payload)
    if _model is None:
        _model = load_regressor()
        logger.info("Production model loaded: random_forest_regressor v1.0.0")
    try:
        result = predict_volume(_model, payload)
    except ValueError as exc:
        logger.error("Invalid input, returned 422: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    logger.info("Prediction returned: %s vehicles/hour", result["predicted_volume"])
    return result
