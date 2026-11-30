import wave
from unittest.mock import patch


def test_audio_response(client, tmp_path):

    registry = {
        "english": {
            "test-model": {
                "model_path": "fake-model.pth"
            }
        }
    }

    # Simulate TTS generating a valid WAV file
    def fake_synthesize(info, text, wav_path, mp3_path):

        with wave.open(str(wav_path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(22050)
            audio.writeframes(b"\x00\x00" * 22050)

        # Placeholder MP3 file
        mp3_path.write_bytes(b"fake mp3 data")

    with patch("main.AUDIO_DIR", tmp_path), \
         patch("main.discover_models", return_value=registry), \
         patch("main.synthesize", side_effect=fake_synthesize):

        response = client.post(
            "/generate",
            data={
                "language": "english",
                "model": "test-model",
                "prompt": "Hello world"
            }
        )

    # Verify HTTP response
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

    # Verify audio player HTML
    assert "<audio" in response.text
    assert "controls" in response.text
    assert ".wav" in response.text
    assert ".mp3" in response.text

    # Verify generated files exist
    wav_files = list(tmp_path.glob("*.wav"))
    mp3_files = list(tmp_path.glob("*.mp3"))

    assert len(wav_files) == 1
    assert len(mp3_files) == 1

    # Verify WAV file format
    with wave.open(str(wav_files[0]), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 22050
        assert audio.getnframes() > 0

    # Verify WAV and MP3 filenames match
    assert wav_files[0].stem == mp3_files[0].stem
