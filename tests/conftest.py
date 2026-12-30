import pytest
from httpx import ASGITransport, AsyncClient
from mongomock_motor import AsyncMongoMockClient

from app.core.config import settings
from app.db.indexes import init_indexes
from app.db.mongo import set_mongo_client
from app.main import create_app


@pytest.fixture(autouse=True)
def mock_mongo(monkeypatch):
    """Provides a fresh in-memory MongoDB instance & isolated AI config for every test."""
    monkeypatch.setattr(settings, "AI_PROVIDER", "off")
    client = AsyncMongoMockClient()
    set_mongo_client(client)
    return client


@pytest.fixture
def auth_database(mock_mongo):
    return mock_mongo[settings.MONGO_DB_AUTH]


@pytest.fixture
def complaints_database(mock_mongo):
    return mock_mongo[settings.MONGO_DB_COMPLAINTS]


@pytest.fixture
async def app_instance(mock_mongo):
    """Initializes app with mocked database and initialized indexes."""
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await init_indexes(auth_db, complaints_db)
    return create_app()


@pytest.fixture
async def client(app_instance):
    """Async HTTP client bound to the test application."""
    transport = ASGITransport(app=app_instance)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

