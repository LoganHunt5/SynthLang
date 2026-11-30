from unittest.mock import patch


def test_synthesis_receives_correct_arguments(client, tmp_path):
    # Fake model registry
    registry = {
        "english": {
            "test-model": {
                "model_path": "fake-model.pth"
            }
        }
    }

    # Use a temporary directory for generated audio
    import main
    main.AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    def fake_synthesize(info, text, wav_path, mp3_path):
        wav_path.write_bytes(b"fake wav data")
        mp3_path.write_bytes(b"fake mp3 data")

    with patch(
        "main.discover_models",
        return_value=registry
    ), patch(
        "main.synthesize",
        side_effect=fake_synthesize
    ) as mock_synthesize:

        response = client.post(
            "/generate",
            data={
                "language": "english",
                "model": "test-model",
                "prompt": "Hello world"
            }
        )

        assert response.status_code == 200

        # Verify synthesis was called exactly once
        mock_synthesize.assert_called_once()

        info, text, wav_path, mp3_path = (
            mock_synthesize.call_args.args
        )

        assert info == registry["english"]["test-model"]
        assert text == "Hello world"

        # Verify both audio files were created
        assert wav_path.exists()
        assert mp3_path.exists()

        assert wav_path.read_bytes() == b"fake wav data"
        assert mp3_path.read_bytes() == b"fake mp3 data"

        # Verify the response contains the audio player
        assert "audio" in response.text.lower()
        assert ".wav" in response.text
        assert ".mp3" in response.text
