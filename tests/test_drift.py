from fastapi.testclient import TestClient
from unittest.mock import patch
from vial_classifier.serve import app

def test_drift_no_logs():
    client=TestClient(app)

    with patch("vial_classifier.serve.drift.load_inference_logs", return_value=[]):
        response = client.get("/drift")

        assert response.status_code == 200
        assert response.json()["num_samples"] == 0
        assert response.json()["error"] == "No logs found"