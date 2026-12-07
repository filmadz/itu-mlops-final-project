from fastapi.testclient import TestClient
from vial_classifier.serve import app
from unittest.mock import patch



def test_invocations_success():
    client = TestClient(app)
    image_bytes = b"fake image data"
    with patch("vial_classifier.serve.urllib.request.urlopen") as mock_urlopen:
            mock_response = mock_urlopen.return_value.__enter__.return_value
            mock_response.read.return_value = b'{"predictions": [1]}'
            mock_response.status = 200
            mock_response.headers.get.return_value = "application/json"
            response = client.post(
                    "/invocations",
                    content=image_bytes,
                     headers={"Content-Type": "image/jpeg"}
                                                            )
            forwarded_request = mock_urlopen.call_args.args[0]

    assert response.status_code == 200
    assert response.json() == {"predictions": [1]}
    assert forwarded_request.data == image_bytes

