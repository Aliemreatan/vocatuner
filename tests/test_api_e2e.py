"""End-to-end FastAPI REST/SSE tests covering dry_run workflow, auth, custom models, and Piper 422 guard."""

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from vocatuner.config import build_settings
from vocatuner.main import create_app


def test_full_dry_run_api_e2e_and_piper_422(tmp_path, tiny_wav_bytes):
    settings = build_settings(
        data_dir=tmp_path / "data",
        envs_dir=tmp_path / "envs",
        host="127.0.0.1",
        port=7860,
        token=None,
        no_auth=True,
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/system/status").status_code == 200
        assert len(client.get("/api/v1/models").json()["models"]) == 8
        assert "tr" in client.get("/api/v1/prompts").json()
        assert len(client.get("/api/v1/datasets/hf/presets").json()["presets"]) == 4

        # Custom model CRUD
        cm = client.post(
            "/api/v1/models/custom",
            json={
                "id": "my_tr_lora",
                "display_name": "My TR LoRA",
                "base_repo": "org/base",
                "adapter_type": "hf_peft",
                "license": "Apache-2.0",
                "commercial_ok": True,
                "languages": ["tr"],
            },
        )
        assert cm.status_code == 201
        assert client.delete("/api/v1/models/custom/my_tr_lora").status_code == 200

        # Create bilingual multi-speaker dataset
        ds = client.post(
            "/api/v1/datasets",
            json={
                "name": "demo",
                "language_mode": "bilingual",
                "target_languages": ["tr", "en"],
                "speaker_mode": "multi",
                "consent_confirmed": True,
            },
        ).json()
        did = ds["id"]
        assert (
            client.post(
                f"/api/v1/datasets/{did}/upload",
                files=[
                    ("files", ("a.wav", tiny_wav_bytes, "audio/wav")),
                    ("files", ("b.wav", tiny_wav_bytes, "audio/wav")),
                ],
            ).status_code
            == 200
        )
        prep = client.post(f"/api/v1/datasets/{did}/preprocess", json={"skip_whisper": True}).json()
        for _ in range(60):
            if client.get(f"/api/v1/jobs/{prep['job_id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        clips_resp = client.get(f"/api/v1/datasets/{did}/clips").json()
        clips = clips_resp["clips"]
        assert len(clips) == 2
        client.patch(
            f"/api/v1/datasets/{did}/clips/{clips[0]['id']}",
            json={"text": "Merhaba <laugh>", "language": "tr", "speaker": "alice"},
        )
        client.patch(
            f"/api/v1/datasets/{did}/clips/{clips[1]['id']}",
            json={"text": "Hello world", "language": "en", "speaker": "bob"},
        )

        # Piper multi-speaker guard returns 422 listing speakers
        bad = client.post(
            "/api/v1/jobs/train",
            json={"dataset_id": did, "model_id": "piper_vits", "preset": "quick"},
        )
        assert bad.status_code == 422 and "alice" in bad.text and "bob" in bad.text

        # Dry-run train completes and produces checkpoint + A/B WAV samples
        tr = client.post(
            "/api/v1/jobs/train",
            json={
                "dataset_id": did,
                "model_id": "dry_run",
                "preset": "quick",
                "advanced_config": {"total_steps": 4, "save_every": 2},
            },
        ).json()
        for _ in range(100):
            if client.get(f"/api/v1/jobs/{tr['job_id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        assert client.get(f"/api/v1/jobs/{tr['job_id']}").json()["status"] == "completed"

        ckpts = client.get("/api/v1/checkpoints").json()["checkpoints"]
        assert len(ckpts) >= 1
        assert client.get(f"/api/v1/checkpoints/{ckpts[0]['id']}/download").status_code == 200

        s_base = client.post(
            "/api/v1/inference/synthesize",
            json={"model_id": "dry_run", "checkpoint_id": None, "text": "Test", "language": "tr"},
        ).json()
        s_ft = client.post(
            "/api/v1/inference/synthesize",
            json={
                "model_id": "dry_run",
                "checkpoint_id": ckpts[0]["id"],
                "text": "Test <laugh>",
                "language": "tr",
                "speaker_id": "alice",
            },
        ).json()
        assert client.get(s_base["audio_url"]).status_code == 200
        assert client.get(s_ft["audio_url"]).status_code == 200


def test_colab_notebook_and_windows_launchers_valid():
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "colab_launcher.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 3
    assert "Aliemreatan/vocatuner" in json.dumps(nb)
    assert (root / "scripts" / "start_windows.ps1").exists()
    assert (root / "scripts" / "start_windows.bat").exists()
    assert (root / "scripts" / "start_runpod.sh").exists()
    assert (root / "docker" / "Dockerfile").exists()


def test_api_security_auth_ssrf_zip_and_subprocess_cancel(tmp_path, tiny_wav_bytes):
    import io
    import zipfile

    # 1. Auth-enabled E2E
    auth_settings = build_settings(
        data_dir=tmp_path / "auth_data",
        envs_dir=tmp_path / "auth_envs",
        host="0.0.0.0",
        port=7860,
        token="secret-test-token",
        no_auth=False,
    )
    with TestClient(create_app(auth_settings)) as client:
        assert client.get("/api/v1/system/status").status_code == 401
        r = client.get("/api/v1/system/status?token=secret-test-token")
        assert r.status_code == 200
        # Cookie set for follow-up requests
        assert client.get("/api/v1/checkpoints").status_code == 200

    # 2. SSRF 400, zip-slip / corrupt ZIP 400, mismatched ckpt 400, ref_audio_path 400, zero-clip 422, cancel subprocess
    settings = build_settings(
        data_dir=tmp_path / "data",
        envs_dir=tmp_path / "envs",
        host="127.0.0.1",
        port=7860,
        token=None,
        no_auth=True,
    )
    with TestClient(create_app(settings)) as client:
        ds = client.post(
            "/api/v1/datasets",
            json={
                "name": "sec",
                "language_mode": "monolingual",
                "target_languages": ["tr"],
                "speaker_mode": "single",
                "consent_confirmed": True,
            },
        ).json()
        did = ds["id"]

        for bad_url in ("http://127.0.0.1/a.wav", "http://169.254.169.254/latest", "http://100.64.0.1/a.wav"):
            resp = client.post(f"/api/v1/datasets/{did}/import-url", json={"url": bad_url})
            assert resp.status_code == 400, f"Expected 400 for {bad_url}, got {resp.status_code}"

        # Corrupt ZIP upload -> 400
        assert (
            client.post(
                f"/api/v1/datasets/{did}/upload",
                files=[("files", ("corrupt.zip", b"not-a-zip", "application/zip"))],
            ).status_code
            == 400
        )

        # Zip-slip checkpoint import -> 400
        bad_buf = io.BytesIO()
        with zipfile.ZipFile(bad_buf, "w") as zf:
            zf.writestr("../escape.bin", b"evil")
        assert (
            client.post(
                "/api/v1/checkpoints/import",
                data={"model_id": "dry_run", "name": "evil"},
                files={"file": ("evil.zip", bad_buf.getvalue(), "application/zip")},
            ).status_code
            == 400
        )

        # Corrupt checkpoint import -> 400
        assert (
            client.post(
                "/api/v1/checkpoints/import",
                data={"model_id": "dry_run", "name": "corrupt"},
                files={"file": ("corrupt.zip", b"not-a-zip", "application/zip")},
            ).status_code
            == 400
        )

        # Valid checkpoint belonging to xtts_v2 rejected when synthesizing with dry_run
        good_buf = io.BytesIO()
        with zipfile.ZipFile(good_buf, "w") as zf:
            zf.writestr("adapter_meta.json", '{"model_id":"xtts_v2"}')
        ck = client.post(
            "/api/v1/checkpoints/import",
            data={"model_id": "xtts_v2", "name": "xtts-ckpt"},
            files={"file": ("ok.zip", good_buf.getvalue(), "application/zip")},
        ).json()
        assert (
            client.post(
                "/api/v1/inference/synthesize",
                json={"model_id": "dry_run", "checkpoint_id": ck["id"], "text": "Merhaba", "language": "tr"},
            ).status_code
            == 400
        )

        # Uncontained ref_audio_path rejected with 400
        assert (
            client.post(
                "/api/v1/inference/synthesize",
                json={"model_id": "dry_run", "text": "Merhaba", "language": "tr", "ref_audio_path": "/etc/passwd"},
            ).status_code
            == 400
        )

        # Upload & preprocess 1 clip, then zero-clip selected_speaker fails with 422
        client.post(
            f"/api/v1/datasets/{did}/upload",
            files=[("files", ("a.wav", tiny_wav_bytes, "audio/wav"))],
        )
        prep = client.post(f"/api/v1/datasets/{did}/preprocess", json={"skip_whisper": True}).json()
        for _ in range(60):
            if client.get(f"/api/v1/jobs/{prep['job_id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        assert (
            client.post(
                "/api/v1/jobs/train",
                json={"dataset_id": did, "model_id": "dry_run", "selected_speaker": "nobody"},
            ).status_code
            == 422
        )

        # Real subprocess cancellation on dry_run train
        tr = client.post(
            "/api/v1/jobs/train",
            json={
                "dataset_id": did,
                "model_id": "dry_run",
                "advanced_config": {"total_steps": 400, "save_every": 200},
            },
        ).json()
        jid = tr["job_id"]
        for _ in range(40):
            if client.get(f"/api/v1/jobs/{jid}").json()["status"] == "running":
                break
            time.sleep(0.03)
        cancel_resp = client.post(f"/api/v1/jobs/{jid}/cancel")
        assert cancel_resp.status_code == 200
        for _ in range(80):
            if client.get(f"/api/v1/jobs/{jid}").json()["status"] == "cancelled":
                break
            time.sleep(0.05)
        assert client.get(f"/api/v1/jobs/{jid}").json()["status"] == "cancelled"

