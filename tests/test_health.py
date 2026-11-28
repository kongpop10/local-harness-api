import httpx
import pytest
import respx
from pydantic import SecretStr

from harness.app import create_app
from harness.config import Settings


@pytest.fixture
def base_settings() -> Settings:
    return Settings(
        gateway_api_key=None,
        upstream_model="",
        max_upstream_lanes=0,
        jev_api_token=None,
        jev_env_file=None,
    )


@respx.mock
async def test_health_ok_and_auto_discovers_upstream(base_settings: Settings) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "any-ignis-model-27b",
                        "active": True,
                        "decode_lanes": 2,
                        "max_model_len": 262_144,
                    }
                ],
            },
        )
    )
    app = create_app(base_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["gateway_port"] == 8092
    assert body["decision_backend"] == "cascade"
    assert body["max_upstream_lanes"] == 2
    assert body["upstream_model"] == "any-ignis-model-27b"


@respx.mock
async def test_models_advertises_virtual_and_discovered_upstream(base_settings: Settings) -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "swapped-model-v3", "active": True, "decode_lanes": 2}],
            },
        )
    )
    app = create_app(base_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/v1/models")
    assert resp.status_code == 200
    ids = [entry["id"] for entry in resp.json()["data"]]
    assert ids == ["local:auto", "local:raw", "local:auto+debug", "swapped-model-v3"]


@respx.mock
async def test_optional_bearer_auth() -> None:
    respx.get("http://127.0.0.1:8080/v1/models").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": []})
    )
    app = create_app(
        Settings(gateway_api_key=SecretStr("secret-token"), jev_api_token=None, jev_env_file=None)
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/v1/models")).status_code == 401
        assert (
            await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (
            await client.get("/v1/models", headers={"Authorization": "Bearer secret-token"})
        ).status_code == 200
