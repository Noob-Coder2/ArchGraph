import os

os.environ.setdefault("ARCHGRAPH_BACKEND_MODE", "local")

from frontend.utils.api_client import APIClient  # noqa: E402


def test_local_mode_is_backend_alive():
    client = APIClient()
    assert client.mode == "local"
    assert client.is_backend_alive() is True


def test_local_mode_invalid_github_url_returns_error_without_network():
    client = APIClient()
    res = client.fetch_github_tree_backend("not-a-github-url")
    assert res.get("status") == "error"
    assert "detail" in res


def test_validate_model_without_key_returns_false():
    client = APIClient()
    ok, msg = client.validate_model("nvidia", "some/model", "")
    assert ok is False
    assert "No API key" in msg
