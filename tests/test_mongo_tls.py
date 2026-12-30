import certifi

from app.db.mongo import _build_client_kwargs


def test_build_client_kwargs_uses_certifi_for_atlas_srv():
    kwargs = _build_client_kwargs("mongodb+srv://user:pass@cluster.mongodb.net/go24")
    assert kwargs == {"tlsCAFile": certifi.where()}


def test_build_client_kwargs_uses_certifi_when_tls_enabled():
    kwargs = _build_client_kwargs("mongodb://host:27017/go24?tls=true")
    assert kwargs == {"tlsCAFile": certifi.where()}


def test_build_client_kwargs_omits_tls_for_plain_localhost():
    assert _build_client_kwargs("mongodb://localhost:27017") == {}
