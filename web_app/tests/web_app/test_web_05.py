from fastapi.testclient import TestClient
from unittest.mock import patch
import main


def test_empty_text(client):
    response = client.post(
        "/generate",
        data={
            "language": "english",
            "model": "test-model",
            "prompt": ""
        }
    )

    assert response.status_code == 422


def test_missing_prompt(client):
    response = client.post(
        "/generate",
        data={
            "language": "english",
            "model": "test-model"
        }
    )

    assert response.status_code == 422


def test_text_exceeds_max_length(client):
    response = client.post(
        "/generate",
        data={
            "language": "english",
            "model": "test-model",
            "prompt": "A" * 1001
        }
    )

    assert response.status_code == 422


def test_empty_language(client):
    response = client.post(
        "/generate",
        data={
            "language": "",
            "model": "test-model",
            "prompt": "Hello world"
        }
    )

    assert response.status_code == 422


def test_empty_model(client):
    response = client.post(
        "/generate",
        data={
            "language": "english",
            "model": "",
            "prompt": "Hello world"
        }
    )

    assert response.status_code == 422


def test_unknown_model(client):
    response = client.post(
        "/generate",
        data={
            "language": "english",
            "model": "invalid-model",
            "prompt": "Hello world"
        }
    )

    assert response.status_code == 400


def test_synthesis_failure(client):
    with patch(
        "main.synthesize",
        side_effect=RuntimeError("Simulated synthesis failure")
    ):
        with patch(
            "main.discover_models",
            return_value={
                "english": {
                    "test-model": {
                        "model_path": "fake-model.pth"
                    }
                }
            }
        ):
            with patch(
                "main.run_in_threadpool",
                side_effect=RuntimeError("Simulated synthesis failure")
            ):
                response = client.post(
                    "/generate",
                    data={
                        "language": "english",
                        "model": "test-model",
                        "prompt": "Hello world"
                    }
                )

                assert response.status_code == 500

def test_synthesis_failure():

    registry = {
        "english": {
            "test-model": {
                "model_path": "fake-model.pth"
            }
        }
    }

    with patch(
        "main.discover_models",
        return_value=registry
    ), patch(
        "main.synthesize",
        side_effect=RuntimeError("Simulated synthesis failure")
    ):

        # Prevent TestClient from re-raising the
        # exception instead of returning HTTP 500.
        with TestClient(
            main.app,
            raise_server_exceptions=False
        ) as test_client:

            response = test_client.post(
                "/generate",
                data={
                    "language": "english",
                    "model": "test-model",
                    "prompt": "Hello world"
                }
            )

            assert response.status_code == 500
