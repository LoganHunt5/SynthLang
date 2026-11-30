def test_homepage_renders(client):
    response = client.get("/")

    assert response.status_code == 200

    # Verify the page title
    assert "<title>SynthLang</title>" in response.text

    # Verify the main heading
    assert "Text-to-Speech Generator" in response.text

    # Verify the required form elements
    assert 'id="language"' in response.text
    assert 'id="model"' in response.text
    assert 'id="prompt"' in response.text

    # Verify the audio output container
    assert 'id="player-container"' in response.text


def test_invalid_route(client):
    response = client.get("/invalid-route")

    assert response.status_code == 404


def test_language_endpoint_requires_parameter(client):
    response = client.get("/language")

    assert response.status_code == 422
