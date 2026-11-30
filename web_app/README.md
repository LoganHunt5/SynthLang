# SynthLang-Website
Commands to run the website:

# on windows:

# Make sure WSL is current, then reset it
wsl --update
wsl --shutdown

# sync uv
uv sync
# 1. Start the VM (skip if `podman machine list` shows it running)
podman machine init
podman machine start

# 2. Build the image (only needed when pyproject.toml/uv.lock/Containerfile change)
podman build -t tts -f Containerfile .

# 3. Run the app locally to test if desired
podman rm -f tts
podman run -d --name tts -p 8000:8000 `
  -v "${PWD}\models:/app/models:ro" `
  -v "${PWD}\vocoder:/app/vocoder:ro" `
  --tmpfs /app/static/audio:rw,size=256m `
  --tmpfs /tmp `
  -e NUMBA_CACHE_DIR=/tmp/numba `
  --read-only `
  localhost/tts

# 4. Save compress and copy the file to the server
podman save -o tts.tar localhost/tts:latest
tar -czf tts.tar.gz tts.tar
scp tts.tar.gz user@server:/tmp/

# on linux
podman load -i /tmp/tts.tar.gz
rm /tmp/tts.tar.gz
podman rm -f tts
podman run -d --name tts -p 8000:8000 \
  -v /path/to/models:/app/models:ro \
  -v /path/to/vocoder:/app/vocoder:ro \
  --tmpfs /app/static/audio:rw,size=256m \
  --tmpfs /tmp \
  -e NUMBA_CACHE_DIR=/tmp/numba \
  --read-only \
  localhost/tts
podman logs tts