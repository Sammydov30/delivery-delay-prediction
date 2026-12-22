"""Schema tests for the delivery-delay API."""
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

VALID = {
    "distance_km": 320.0, "promised_days": 3, "weight_kg": 2.5, "price": 15000,
    "is_peak": 1, "seller_prior_orders": 40, "seller_prior_late_rate": 0.22,
    "category": "home", "carrier": "Kwik",
}


def test_health_ok():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_valid_order_scores():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["late_risk"] <= 1.0
    assert body["high_risk"] == body["send_sms"]


def test_invalid_order_rejected():
    bad = {**VALID, "promised_days": -3, "seller_prior_late_rate": 5}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
