import pytest

from app.data import DataStore
from app.settings import Settings


@pytest.fixture
def study(tmp_path):
    settings = Settings(home=tmp_path)
    store = DataStore(settings.home)
    manifest = store.fixture(start="2014-01-02", end="2023-01-06")
    return settings, store, manifest
