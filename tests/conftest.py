import pytest
from aitk_fake import Fake

from atk_mcp.client import Client


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


@pytest.fixture
def client(fake):
    # Both given, so nothing comes from the developer's own settings.
    return Client("http://127.0.0.1:8675", "", fake.transport)
