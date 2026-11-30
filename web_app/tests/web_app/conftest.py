import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Add the web_app root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
