from fastapi.testclient import TestClient
from vial_classifier.serve import app
from unittest.mock import patch
def test_version_missing():
 client = TestClient(app)

 with patch("vial_classifier.serve.Path.exists", return_value=False):
        response = client.get("/version")

        assert response.status_code ==200
        assert response.json()["model_version"] == "unknown"