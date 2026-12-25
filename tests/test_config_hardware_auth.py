"""Tests for config, hardware/OS probing, and single-user token auth."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vocatuner.auth import COOKIE_NAME, create_auth_middleware, generate_access_token
from vocatuner.config import build_settings, detect_runtime_env
from vocatuner.hardware import classify_vram_tier, probe_hardware


def test_detect_runtime_env():
    assert detect_runtime_env({"RUNPOD_POD_ID": "abc"}, False, False) == "runpod"
    assert detect_runtime_env({}, True, False) == "colab"
    assert detect_runtime_env({}, False, True) == "kaggle"
    assert detect_runtime_env({}, False, False) == "local"


def test_classify_vram_tier():
    assert classify_vram_tier(None) == "cpu_only"
    assert classify_vram_tier(6000) == "cpu_only"
    assert classify_vram_tier(15360) == "t4_16gb"
    assert classify_vram_tier(24576) == "gpu_24gb"
    assert classify_vram_tier(40960) == "gpu_40gb_plus"


def test_build_settings_colab_uses_tmp_envs(tmp_path, monkeypatch):
    monkeypatch.setattr("vocatuner.config.detect_runtime_env", lambda *a, **kw: "colab")
    s = build_settings(
        data_dir=tmp_path / "drive",
        envs_dir=None,
        host="0.0.0.0",
        port=7860,
        token=None,
        no_auth=False,
    )
    assert str(s.envs_dir) == "/tmp/vocatuner-envs"
    assert s.auth_enabled is True
    assert s.access_token is not None and len(s.access_token) >= 24


def test_build_settings_blocks_no_auth_on_public_bind(tmp_path):
    with pytest.raises(ValueError, match="no_auth"):
        build_settings(
            data_dir=tmp_path / "d",
            envs_dir=None,
            host="0.0.0.0",
            port=7860,
            token=None,
            no_auth=True,
        )


def test_auth_token_cookie_and_sse_gate():
    token = generate_access_token()
    assert len(token) >= 24

    app = FastAPI()
    app.middleware("http")(create_auth_middleware(token="secret-123", enabled=True))

    @app.get("/api/v1/ping")
    def ping():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/api/v1/ping").status_code == 401
    # Wrong token stays 401
    assert client.get("/api/v1/ping?token=wrong").status_code == 401
    # Bearer header works
    assert client.get("/api/v1/ping", headers={"Authorization": "Bearer secret-123"}).status_code == 200
    # Valid query token issues HttpOnly cookie for SSE/EventSource
    resp = client.get("/api/v1/ping?token=secret-123")
    assert resp.status_code == 200
    assert COOKIE_NAME in resp.cookies
    assert client.get("/api/v1/ping").status_code == 200


def test_probe_hardware_returns_valid_fields(tmp_path):
    hw = probe_hardware(tmp_path)
    assert hw.cpu_cores >= 1
    assert hw.ram_total_mb >= 128
    assert hw.tier in ("cpu_only", "t4_16gb", "gpu_24gb", "gpu_40gb_plus")
    assert hw.os_name in ("linux", "windows", "darwin") or len(hw.os_name) > 0
