def test_repeated_requests(client):

    # Submit multiple requests to verify
    # the backend remains responsive.

    for i in range(3):
        response = client.post(
            "/generate",
            data={
                "language": "english",
                "model": "invalid-model",
                "prompt": f"Test request {i + 1}"
            }
        )

        # Invalid model should be rejected
        # without running TTS synthesis.
        assert response.status_code == 400
