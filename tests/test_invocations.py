import base64
import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from vial_classifier.serve import app


def _post_invocations(content, content_type):
    """POST to /invocations with the MLflow scoring server mocked.

    Returns the response and the request that serve.py forwarded upstream.
    """
    client = TestClient(app)
    with patch("vial_classifier.serve.urllib.request.urlopen") as mock_urlopen:
        mock_response = mock_urlopen.return_value.__enter__.return_value
        mock_response.read.return_value = b'{"predictions": [1]}'
        mock_response.status = 200
        mock_response.headers.get.return_value = "application/json"
        response = client.post(
            "/invocations",
            content=content,
            headers={"Content-Type": content_type},
        )
        forwarded_request = mock_urlopen.call_args.args[0]
    return response, forwarded_request


def test_invocations_success():
    """A raw binary image is wrapped as JSON (base64) for the scoring server."""
    image_bytes = b"fake image data"
    response, forwarded = _post_invocations(image_bytes, "image/jpeg")

    assert response.status_code == 200
    assert response.json() == {"predictions": [1]}
    assert forwarded.headers["Content-type"] == "application/json"
    assert json.loads(forwarded.data) == {
        "instances": [base64.b64encode(image_bytes).decode("ascii")]
    }


def test_invocations_octet_stream_is_wrapped():
    """application/octet-stream is treated as a binary image as well."""
    image_bytes = b"\x89PNG\r\n\x1a\n binary \x00\xff"
    response, forwarded = _post_invocations(image_bytes, "application/octet-stream")

    assert response.status_code == 200
    assert forwarded.headers["Content-type"] == "application/json"
    assert json.loads(forwarded.data) == {
        "instances": [base64.b64encode(image_bytes).decode("ascii")]
    }


def test_invocations_json_is_forwarded_unchanged():
    """JSON requests keep working exactly as before."""
    body = b'{"instances": ["already-base64"]}'
    response, forwarded = _post_invocations(body, "application/json")

    assert response.status_code == 200
    assert forwarded.headers["Content-type"] == "application/json"
    assert forwarded.data == body