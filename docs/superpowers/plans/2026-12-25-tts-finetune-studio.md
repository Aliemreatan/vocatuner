# TTS Fine-Tune Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish `tts-finetune-studio`, a portable, cross-platform (Google Colab + Native Windows 10/11 + Linux/RunPod) open-source TTS fine-tuning and voice-cloning web studio supporting classic and modern expressive multilingual/bilingual models, single and multi-speaker datasets, 4 dataset ingestion sources (including streaming Hugging Face pull), isolated per-model environments, and a zero-emoji GitHub release with visual assets.

**Architecture:** A lightweight Python FastAPI core server serves a prebuilt static React/TypeScript studio UI on a single port (`7860`, zero Node.js required at runtime) backed by SQLite (`studio.db`) and a two-lane job manager (`gpu_lane` + `io_lane`). Each TTS model runs lazily on demand inside an isolated `uv`/venv subprocess communicating via a strict stdout JSONL protocol and cross-platform cooperative `cancel.flag` + OS signals.

**Tech Stack:** Python 3.10-3.12 (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `soundfile`, `numpy`, `faster-whisper`, `datasets`, `huggingface_hub`, `python-multipart`, `sse-starlette`, `pytest`), React 18 + TypeScript + Vite (built into `backend/tts_studio/static`), SQLite, `uv`, `ffmpeg`, GitHub CLI (`gh`).

**Spec:** `docs/superpowers/specs/2026-12-25-tts-finetune-studio-design.md`

## Global Constraints

- Python 3.10-3.12; all paths via `pathlib.Path`; cross-platform Windows (`Scripts/python.exe`, `CREATE_NEW_PROCESS_GROUP` + `CTRL_BREAK_EVENT`, `taskkill /T /F` fallback) and POSIX (`bin/python`, `start_new_session=True` + `SIGTERM`, `SIGKILL` fallback) support.
- Zero upfront model weight or model venv downloads during install/dev/CI; all 7 real adapters install strictly on demand; local/CI tests use only `dry_run` and tiny synthetic audio.
- Compiled frontend bundle lives in `backend/tts_studio/static/` and is committed to Git so end users on Colab/RunPod/Windows need zero Node.js.
- Default bind `127.0.0.1:7860`; public exposure (Colab tunnel / RunPod / `--host 0.0.0.0`) enforces single-user token auth (`?token=` -> `HttpOnly` cookie; `--no-auth` opt-out for local only).
- Hugging Face `import-hf` MUST use `streaming=True` and enforce `max_clips` / `max_minutes` caps; `hf_token` is never persisted to disk; `push-hf` defaults to `private=true`.
- External URL ingestion covers direct public audio and `.zip`/`.tar.gz` only (no `yt-dlp`), with `500 MB` default cap, MIME/magic-byte check, zip-slip/symlink protection, and SSRF private/loopback IP blocking.
- Canonical `emotion` enum: `["neutral", "happy", "sad", "angry", "fear", "surprised", "excited", "whisper"]`; inline tags (`<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`) preserved ONLY for `orpheus_3b` and stripped for all other adapters.
- Dataset consent gate (`consent_confirmed=true`) required on creation/import; `speaker_mode` supports `"single"` and `"multi"`; `language_mode` supports `"monolingual"`, `"bilingual"`, and `"multilingual"`.
- UI defaults to Turkish (`tr`) with 1-click English (`en`) switch.
- GitHub repository description, `README.md`, and all GitHub documentation MUST contain zero emojis (no Unicode emoji codepoints and no `:emoji:` shortcodes).
- Single-active-GPU lane (`gpu_lane`, FIFO queue for `train` and GPU `preprocess`; `409 Conflict` for GPU `synthesize` during active `train`) and separate `io_lane` (max 2 concurrent jobs for `model_install`, `import_hf`, `import_url`).

## Review Focus

1. **Unbounded Hugging Face streaming and malformed rows** (Task 3): HF dataset with 1000+ rows or empty audio/text rows must stop at `max_clips`/`max_minutes` and skip malformed items without OOM or crash.
2. **Zip-slip / symlink traversal and SSRF in URL and checkpoint imports** (Task 3 and Task 7): Archives with `../escape.txt` or symlinks and URLs pointing to `127.0.0.1`/`169.254.169.254` must be rejected with `400` without touching disk outside target directory.
3. **Inline paralinguistic tag leakage across incompatible models** (Task 5 and Task 6): `"Merhaba <laugh> nasılsın?"` must keep `<laugh>` in `orpheus_3b` prepared manifest and strip it cleanly in `xtts_v2`, `piper_vits`, `voxcpm2`, `f5_tts`, `qwen3_tts`, and `zonos3_mini`.
4. **Multi-speaker dataset paired with single-speaker-only `piper_vits`** (Task 6 and Task 8): Training `piper_vits` on a 2+ speaker dataset without `selected_speaker` must fail fast with `422` listing available speakers, and succeed when `selected_speaker` filters clips to 1 speaker.
5. **Concurrent GPU conflict and cross-platform cancellation** (Task 7): Calling sync GPU `synthesize` while a GPU `train` job holds `gpu_lane` must immediately return `409 Conflict` (while CPU `dry_run` / `piper_vits` or `io_lane` jobs remain unblocked), and cancelling a running job must write `cancel.flag`, cleanly terminate the subprocess, and mark job `cancelled` with no orphan process.

## File Structure

- Root: `pyproject.toml`, `LICENSE` (MIT), `.gitignore`, `README.md`
- `docs/assets/`: `hero-banner.png`, `studio-ui-preview.png`
- `backend/tts_studio/`:
  - `__init__.py`
  - `config.py` — environment detection (`colab`/`kaggle`/`runpod`/`local`), storage paths, defaults
  - `hardware.py` — OS, CPU, RAM, disk, CUDA GPU/VRAM tier probe, `ffmpeg`/`uv`/`espeak-ng` check
  - `auth.py` — single-user token verification, `?token=` -> `HttpOnly` cookie middleware
  - `storage.py` — SQLite schema (`datasets`, `clips`, `jobs`, `checkpoints`, `samples`, `custom_models`) and CRUD repository
  - `main.py` — FastAPI app factory, lifespan, static SPA mount
  - `cli.py` — `tts-studio` CLI entrypoint (`--host`, `--port`, `--data-dir`, `--envs-dir`, `--no-auth`, `--token`)
  - `static/` — prebuilt React/TypeScript Vite bundle (committed to Git)
- `backend/tts_studio/datasets/`:
  - `__init__.py`
  - `schemas.py` — Pydantic models for datasets, clips, HF inspect/import, URL import, canonical enums
  - `prompts.py` — built-in TR, EN, and bilingual TR+EN guided recording prompt decks
  - `ingest_upload.py` — multi-file raw audio upload, browser mic clip save, ready LJSpeech/JSONL ZIP import
  - `ingest_hf.py` — curated HF presets, `inspect_hf_dataset` (streaming peek 3 rows), `import_hf_dataset` (streaming with caps)
  - `ingest_url.py` — SSRF-safe direct audio and `.zip`/`.tar.gz` fetcher with magic-byte and zip-slip/symlink guards
  - `preprocess.py` — `ffmpeg` normalize/VAD split, `faster-whisper` transcription/language detect, quality flags, canonical `manifest.jsonl`, language/speaker diagnostics, bilingual balancing
- `backend/tts_studio/models/`:
  - `__init__.py`
  - `base.py` — `ModelSpec`, `PrepareConfig`, `TrainConfig`, `InferRequest`, `ModelAdapter`, `strip_inline_tags`, `extract_inline_tags`, JSONL event helpers
  - `env_manager.py` — cross-platform lazy `uv`/venv creator, `.ready.json` marker, `resolve_venv_python`
  - `registry.py` — built-in 7 real adapters + `dry_run` + SQLite-backed custom models
  - `adapters/`: `__init__.py`, `dry_run.py`, `voxcpm2.py`, `zonos3_mini.py`, `orpheus_3b.py`, `qwen3_tts.py`, `f5_tts.py`, `xtts_v2.py`, `piper_vits.py`, `custom.py`
- `backend/tts_studio/jobs/`:
  - `__init__.py`
  - `manager.py` — two-lane scheduler (`gpu_lane` + `io_lane`), subprocess JSONL reader, `cancel.flag` + OS signals, SSE replay/live stream, checkpoint ZIP pack/import (with `MODEL_CARD.md`) and `push-hf`
- `backend/tts_studio/launchers/`:
  - `__init__.py`
  - `tunnel.py` — optional `cloudflared` quick tunnel launcher helper for Colab
- `backend/tts_studio/api/`:
  - `__init__.py`
  - `system.py` — `/system/status`, `/models`, `/models/{model_id}/install`, `/models/custom`
  - `datasets.py` — dataset CRUD, upload, mic record, HF inspect/import, URL import, preprocess, clips CRUD/audio
  - `training.py` — train, jobs CRUD/cancel/SSE, checkpoints list/download/import/push-hf, synthesize, sample audio
  - `router.py` — mounts all `/api/v1` sub-routers
- `frontend/`: `package.json`, `tsconfig.json`, `vite.config.ts`, `index.html`, `src/{main,App,i18n,types}.ts(x)`, `src/api/client.ts`, `src/styles.css`, `src/components/{Step1Sources,Step2Prepare,Step3Train,Step4Playground}.tsx`
- Launchers: `notebooks/colab_launcher.ipynb`, `scripts/{start_windows.ps1,start_windows.bat,start_runpod.sh}`, `docker/Dockerfile`
- Tests: `tests/{conftest,test_config_hardware_auth,test_storage,test_dataset_ingest,test_preprocess_manifest,test_models_dry_run,test_models_registry_env,test_jobs_sse_checkpoints,test_api_e2e,test_github_docs}.py`

---

### Task 1: Repo Bootstrap, Config, Hardware/OS Probe, and Single-User Auth

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `.gitignore`
- Create: `backend/tts_studio/__init__.py`, `backend/tts_studio/config.py`, `backend/tts_studio/hardware.py`, `backend/tts_studio/auth.py`
- Create: `tests/conftest.py`, `tests/test_config_hardware_auth.py`

**Interfaces:**
- Consumes: Python stdlib + `fastapi`, `pydantic`, `pytest`
- Produces:
  - `config.py`: `AppSettings`, `detect_runtime_env(env: dict[str, str], colab_marker: bool, kaggle_marker: bool) -> Literal["colab", "kaggle", "runpod", "local"]`, `build_settings(data_dir: Path | None, envs_dir: Path | None, host: str, port: int, token: str | None, no_auth: bool) -> AppSettings`
  - `hardware.py`: `HardwareStatus` (Pydantic model with `os_name`, `runtime_env`, `gpu_name`, `vram_total_mb`, `vram_free_mb`, `cpu_cores`, `ram_total_mb`, `disk_free_gb`, `tier: Literal["cpu_only", "t4_16gb", "gpu_24gb", "gpu_40gb_plus"]`, `has_ffmpeg`, `has_uv`, `has_espeak_ng`), `classify_vram_tier(vram_total_mb: int | None) -> str`, `probe_hardware(data_dir: Path) -> HardwareStatus`
  - `auth.py`: `COOKIE_NAME = "tts_studio_session"`, `generate_access_token() -> str`, `create_auth_middleware(token: str | None, enabled: bool) -> Callable`

- [ ] **Step 1: Initialize git repo and project metadata files**

Run `git init -b main` in `/home/antigravity/tts-finetune-studio`, create MIT `LICENSE`, `.gitignore` (ignoring `*.wav`, `*.ckpt`, `*.safetensors`, `*.onnx`, `studio.db`, `envs/`, `frontend/node_modules/`, `__pycache__/`, `.venv/`, `.pytest_cache/`, while explicitly NOT ignoring `backend/tts_studio/static/`), and `pyproject.toml` with package dir `backend`, console script `tts-studio = "tts_studio.cli:main"`, core dependencies (`fastapi`, `uvicorn`, `pydantic`, `aiosqlite`, `httpx`, `soundfile`, `numpy`, `faster-whisper`, `datasets`, `huggingface_hub`, `python-multipart`, `sse-starlette`), dev extras (`pytest`, `pytest-asyncio`), and `package-data` including `static/**/*`. Ensure `pytest` and core lightweight deps are installed in the local Python environment (`uv pip install --system` or project `.venv`; verify `ffmpeg` and install via `sudo apt-get install -y ffmpeg` only if needed for local audio preprocessing tests — zero TTS weights downloaded).

- [ ] **Step 2: Write the failing test**

Create `tests/conftest.py` (fixtures: `tmp_data_dir`, `tiny_wav_bytes` generating a 1.5s 24kHz mono PCM sine WAV using `numpy` + `soundfile`) and `tests/test_config_hardware_auth.py`:

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tts_studio.config import detect_runtime_env, build_settings
from tts_studio.hardware import classify_vram_tier
from tts_studio.auth import create_auth_middleware, COOKIE_NAME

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
    monkeypatch.setattr("tts_studio.config.detect_runtime_env", lambda *a, **kw: "colab")
    s = build_settings(data_dir=tmp_path / "drive", envs_dir=None, host="0.0.0.0", port=7860, token=None, no_auth=False)
    assert str(s.envs_dir) == "/tmp/tts-finetune-envs"
    assert s.auth_enabled is True
    assert s.access_token is not None and len(s.access_token) >= 24

def test_auth_token_cookie_and_sse_gate():
    app = FastAPI()
    app.middleware("http")(create_auth_middleware(token="secret-123", enabled=True))
    @app.get("/api/v1/ping")
    def ping():
        return {"ok": True}
    client = TestClient(app)
    assert client.get("/api/v1/ping").status_code == 401
    resp = client.get("/api/v1/ping?token=secret-123")
    assert resp.status_code == 200
    assert COOKIE_NAME in resp.cookies
    assert client.get("/api/v1/ping").status_code == 200
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_config_hardware_auth.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tts_studio'`.

- [ ] **Step 4: Implement `config.py`, `hardware.py`, and `auth.py`**

Implement the exact signatures above. In `config.py`, default `host="127.0.0.1"`, `port=7860`, disable auth only when `no_auth=True` and `host in ("127.0.0.1", "localhost")`, and raise `ValueError` if `no_auth=True` is combined with public bind `0.0.0.0` (unless `allow_public_no_auth=True`). In `hardware.py`, shell out to `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits` with graceful fallback to CPU-only; check `shutil.which("ffmpeg" | "uv" | "espeak-ng")`. In `auth.py`, use `hmac.compare_digest`, accept `Authorization: Bearer <token>`, `?token=<token>`, or `HttpOnly` `SameSite=Lax` cookie, and set the cookie on valid `?token=` login.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_config_hardware_auth.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml LICENSE .gitignore backend/tts_studio/__init__.py backend/tts_studio/config.py backend/tts_studio/hardware.py backend/tts_studio/auth.py tests/conftest.py tests/test_config_hardware_auth.py
git commit -m "feat: bootstrap repo with config, hardware probe, and token auth"
```

---

### Task 2: SQLite Storage Layer, Canonical Schemas, and Guided Prompt Decks

**Files:**
- Create: `backend/tts_studio/storage.py`
- Create: `backend/tts_studio/datasets/__init__.py`, `backend/tts_studio/datasets/schemas.py`, `backend/tts_studio/datasets/prompts.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: `pathlib.Path`, `sqlite3`, `pydantic`
- Produces:
  - `datasets/schemas.py`: `CANONICAL_EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "surprised", "excited", "whisper")`, `INLINE_TAGS = ("<laugh>", "<chuckle>", "<sigh>", "<cough>", "<sniffle>", "<groan>", "<yawn>", "<gasp>")`, `DatasetCreate`, `DatasetUpdate`, `DatasetRecord`, `ClipRecord`, `ClipUpdate`, `HFInspectRequest`, `HFImportRequest`, `URLImportRequest`, `CustomModelCreate`, `JobRecord`, `CheckpointRecord`, `SampleRecord`
  - `datasets/prompts.py`: `get_prompt_decks() -> dict[str, list[dict[str, str]]]` returning `"tr"`, `"en"`, and `"bilingual"` decks (each >= 20 phonetically varied neutral + emotional sentences)
  - `storage.py`: `StudioStore(db_path: Path)` with methods `init_schema()`, `create_dataset(...)`, `list_datasets()`, `get_dataset(id)`, `update_dataset(id, patch)`, `delete_dataset(id)`, `upsert_clip(clip)`, `list_clips(dataset_id)`, `get_clip(dataset_id, clip_id)`, `update_clip(dataset_id, clip_id, patch)`, `create_job(...)`, `update_job(job_id, **fields)`, `get_job(job_id)`, `list_jobs()`, `create_checkpoint(...)`, `list_checkpoints()`, `get_checkpoint(id)`, `create_sample(...)`, `get_sample(id)`, `create_custom_model(...)`, `list_custom_models()`, `delete_custom_model(model_id)`

- [ ] **Step 1: Write the failing test**

Create `tests/test_storage.py`:

```python
import pytest
from pydantic import ValidationError
from tts_studio.datasets.schemas import DatasetCreate, ClipRecord, CANONICAL_EMOTIONS
from tts_studio.datasets.prompts import get_prompt_decks
from tts_studio.storage import StudioStore

def test_dataset_requires_consent():
    with pytest.raises(ValidationError):
        DatasetCreate(name="test", language_mode="bilingual", target_languages=["tr", "en"], speaker_mode="single", consent_confirmed=False)

def test_clip_rejects_unknown_emotion():
    with pytest.raises(ValidationError):
        ClipRecord(id="c1", dataset_id="d1", audio_path="clips/c1.wav", duration_sec=2.0, sample_rate=24000, text="hi", language="en", emotion="sleepy", speaker="s1")
    assert "neutral" in CANONICAL_EMOTIONS and "whisper" in CANONICAL_EMOTIONS

def test_store_crud_and_cascade(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    ds = store.create_dataset(DatasetCreate(name="my-tr", language_mode="bilingual", target_languages=["tr", "en"], speaker_mode="multi", consent_confirmed=True))
    store.upsert_clip(ClipRecord(id="clip_0001", dataset_id=ds.id, audio_path="clips/clip_0001.wav", duration_sec=3.2, sample_rate=24000, text="Merhaba", language="tr", emotion="happy", speaker="spk_a"))
    updated = store.update_clip(ds.id, "clip_0001", {"speaker": "spk_b", "emotion": "excited"})
    assert updated.speaker == "spk_b"
    assert updated.emotion == "excited"
    store.delete_dataset(ds.id)
    assert store.list_clips(ds.id) == []

def test_prompt_decks_cover_tr_en_bilingual():
    decks = get_prompt_decks()
    for key in ("tr", "en", "bilingual"):
        assert len(decks[key]) >= 20
        assert all({"id", "text", "language", "emotion"} <= set(item.keys()) for item in decks[key])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_storage.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `schemas.py`, `prompts.py`, and `storage.py`**

Use WAL mode and `PRAGMA foreign_keys = ON` in `StudioStore` with `ON DELETE CASCADE` on `clips`. Validate `consent_confirmed=True` on `DatasetCreate` via Pydantic validator, and validate `emotion in CANONICAL_EMOTIONS` on `ClipRecord`/`ClipUpdate`. Keep `hf_token` excluded from every schema stored in SQLite.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_storage.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/storage.py backend/tts_studio/datasets/__init__.py backend/tts_studio/datasets/schemas.py backend/tts_studio/datasets/prompts.py tests/test_storage.py
git commit -m "feat: add SQLite storage, canonical schemas, and prompt decks"
```

---

### Task 3: 4-Source Dataset Ingestion (Upload/Mic, HF Streaming, URL/Archive)

**Files:**
- Create: `backend/tts_studio/datasets/ingest_upload.py`, `backend/tts_studio/datasets/ingest_hf.py`, `backend/tts_studio/datasets/ingest_url.py`
- Test: `tests/test_dataset_ingest.py`

**Interfaces:**
- Consumes: `schemas.py`, `storage.py`, `httpx`, `soundfile`, `datasets` (lazy import)
- Produces:
  - `ingest_upload.py`: `save_raw_audio(dataset_dir: Path, filename: str, content: bytes) -> Path`, `import_ready_archive(dataset_dir: Path, zip_bytes: bytes, default_language: str, default_speaker: str) -> list[ClipRecord]` (supports LJSpeech `metadata.csv` + `wavs/` and `manifest.jsonl`)
  - `ingest_hf.py`: `HF_PRESETS: list[dict]`, `detect_columns(row: dict) -> dict[str, str | None]`, `inspect_hf_dataset(req: HFInspectRequest, loader: Callable | None = None) -> dict`, `import_hf_dataset(dataset_dir: Path, dataset_id: str, req: HFImportRequest, loader: Callable | None = None, on_progress: Callable | None = None) -> list[ClipRecord]`
  - `ingest_url.py`: `validate_public_url(url: str, allow_private: bool = False) -> None`, `safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]`, `safe_extract_tar(tar_path: Path, target_dir: Path) -> list[Path]`, `import_from_url(dataset_dir: Path, dataset_id: str, req: URLImportRequest, allow_private: bool = False, max_bytes: int = 500 * 1024 * 1024, transport: httpx.BaseTransport | None = None) -> list[Path]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_dataset_ingest.py` covering Review Focus #1 (streaming cap + malformed rows) and #2 (zip-slip/symlink + SSRF):

```python
import io, zipfile, pytest, numpy as np
from tts_studio.datasets.ingest_hf import HF_PRESETS, inspect_hf_dataset, import_hf_dataset
from tts_studio.datasets.ingest_url import validate_public_url, safe_extract_zip
from tts_studio.datasets.ingest_upload import import_ready_archive
from tts_studio.datasets.schemas import HFInspectRequest, HFImportRequest

def test_hf_presets_include_turkish_and_english():
    ids = {p["repo_id"] for p in HF_PRESETS}
    assert {"atasoglu/turkish-emotional-speech-11h", "serdarcaglar/turkish-tts-audiobooks", "MrDragonFox/Elise", "keithito/lj_speech"} <= ids

def test_hf_streaming_respects_max_clips_and_skips_bad_rows(tmp_path):
    sr = 24000
    good_arr = np.zeros(sr * 2, dtype=np.float32)
    def fake_loader(*args, streaming=False, **kwargs):
        assert streaming is True
        yield {"audio": None, "text": "bad row"}
        yield {"audio": {"array": good_arr, "sampling_rate": sr}, "text": ""}
        for i in range(500):
            yield {"audio": {"array": good_arr, "sampling_rate": sr}, "text": f"line {i}", "speaker": "spk1" if i % 2 == 0 else "spk2", "language": "tr"}
    clips = import_hf_dataset(tmp_path, "d1", HFImportRequest(repo_id="org/ds", max_clips=3, max_minutes=15, speaker_value="spk1"), loader=fake_loader)
    assert len(clips) == 3
    assert all(c.speaker == "spk1" and c.language == "tr" for c in clips)

def test_hf_inspect_autodetects_columns():
    def fake_loader(*args, streaming=False, **kwargs):
        assert streaming is True
        yield {"audio": {"array": [], "sampling_rate": 16000}, "transcription": "hi", "speaker_id": "a", "lang": "en"}
    info = inspect_hf_dataset(HFInspectRequest(repo_id="org/ds"), loader=fake_loader)
    assert info["suggested_columns"]["audio_col"] == "audio"
    assert info["suggested_columns"]["text_col"] == "transcription"
    assert info["suggested_columns"]["speaker_col"] == "speaker_id"

def test_url_blocks_ssrf_and_ytdlp_style_hosts():
    for bad in ("http://127.0.0.1/a.wav", "http://169.254.169.254/latest/meta-data", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            validate_public_url(bad, allow_private=False)

def test_zip_slip_and_symlink_rejected(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    zp = tmp_path / "bad.zip"
    zp.write_bytes(buf.getvalue())
    with pytest.raises(ValueError):
        safe_extract_zip(zp, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()

def test_ready_ljspeech_zip_import(tmp_path, tiny_wav_bytes):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("metadata.csv", "001|Merhaba dünya|Merhaba dünya\n")
        zf.writestr("wavs/001.wav", tiny_wav_bytes)
    clips = import_ready_archive(tmp_path, buf.getvalue(), default_language="tr", default_speaker="user")
    assert len(clips) == 1
    assert clips[0].text == "Merhaba dünya"
    assert clips[0].language == "tr"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ingest_upload.py`, `ingest_hf.py`, and `ingest_url.py`**

Key requirements:
- `ingest_hf.py`: always call `datasets.load_dataset(..., streaming=True)` (pass `token=req.hf_token` if provided, never write token to disk/logs); break immediately once `len(clips) >= req.max_clips` or `total_sec >= req.max_minutes * 60`; normalize `emotion` if present in metadata and in `CANONICAL_EMOTIONS` else `"neutral"`.
- `ingest_url.py`: resolve hostname via `socket.getaddrinfo` and reject loopback, private, link-local, multicast, and reserved IPs when `allow_private=False`; check `http`/`https` scheme only; stream download counting bytes up to `max_bytes`; inspect file magic bytes (`RIFF`, `ID3`/`\xff\xfb`, `fLaC`, `OggS`, `PK\x03\x04`, `\x1f\x8b`); check `member.is_dir()` and resolved target path containment plus symlink external_attr (`(zinfo.external_attr >> 16) & 0o170000 == 0o120000` in zip; `member.issym() or member.islnk()` in tar).
- `ingest_upload.py`: reuse `safe_extract_zip` for ready dataset archives; sanitize uploaded filenames to prevent path traversal.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset_ingest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/datasets/ingest_upload.py backend/tts_studio/datasets/ingest_hf.py backend/tts_studio/datasets/ingest_url.py tests/test_dataset_ingest.py
git commit -m "feat: add 4-source dataset ingestion with HF streaming and security guards"
```

---

### Task 4: Audio Preprocessing, Quality Flags, Canonical Manifest, and Bilingual Balancing

**Files:**
- Create: `backend/tts_studio/datasets/preprocess.py`
- Test: `tests/test_preprocess_manifest.py`

**Interfaces:**
- Consumes: `schemas.ClipRecord`, `soundfile`, `numpy`, optional `ffmpeg` and `faster_whisper`
- Produces:
  - `compute_quality_flags(duration_sec: float, text: str, rms_dbfs: float) -> list[str]` (flags: `too_short`, `too_long`, `empty_text`, `too_quiet`)
  - `split_audio_energy_vad(samples: np.ndarray, sample_rate: int, min_sec: float = 2.0, max_sec: float = 12.0, silence_db: float = -40.0) -> list[tuple[int, int]]`
  - `normalize_waveform(samples: np.ndarray, peak_db: float = -1.0) -> np.ndarray`
  - `write_manifest(clips: list[ClipRecord], manifest_path: Path) -> None` and `read_manifest(manifest_path: Path) -> list[ClipRecord]`
  - `compute_diagnostics(clips: list[ClipRecord], target_languages: list[str]) -> dict` (language counts/minutes/warnings if <15% or <1.5 min; speaker counts/minutes)
  - `balance_bilingual_clips(clips: list[ClipRecord], enabled: bool = True, max_oversample: int = 2) -> list[ClipRecord]`
  - `preprocess_dataset(dataset_dir: Path, dataset_id: str, target_languages: list[str], default_speaker: str, transcriber: Callable | None = None, skip_whisper_if_text: bool = True, on_progress: Callable | None = None) -> list[ClipRecord]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_preprocess_manifest.py`:

```python
import numpy as np
from tts_studio.datasets.preprocess import (
    compute_quality_flags, split_audio_energy_vad, normalize_waveform,
    write_manifest, read_manifest, compute_diagnostics, balance_bilingual_clips,
)
from tts_studio.datasets.schemas import ClipRecord

def test_quality_flags():
    assert set(compute_quality_flags(0.5, "", -50.0)) == {"too_short", "empty_text", "too_quiet"}
    assert compute_quality_flags(18.0, "ok", -20.0) == ["too_long"]
    assert compute_quality_flags(4.2, "Merhaba", -18.0) == []

def test_vad_splits_silence_gaps():
    sr = 16000
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr)
    silence = np.zeros(sr * 1)
    audio = np.concatenate([tone, silence, tone]).astype(np.float32)
    segs = split_audio_energy_vad(audio, sr, min_sec=2.0, max_sec=12.0)
    assert len(segs) == 2

def test_manifest_roundtrip_and_diagnostics(tmp_path):
    clips = [
        ClipRecord(id=f"c{i}", dataset_id="d1", audio_path=f"clips/c{i}.wav", duration_sec=5.0, sample_rate=24000, text="hi", language="tr", emotion="neutral", speaker="s1")
        for i in range(6)
    ] + [
        ClipRecord(id="e1", dataset_id="d1", audio_path="clips/e1.wav", duration_sec=5.0, sample_rate=24000, text="hi", language="en", emotion="neutral", speaker="s2")
    ]
    mp = tmp_path / "manifest.jsonl"
    write_manifest(clips, mp)
    assert len(read_manifest(mp)) == 7
    diag = compute_diagnostics(clips, ["tr", "en"])
    assert diag["languages"]["tr"]["count"] == 6
    assert diag["languages"]["en"]["warning"] is True
    assert set(diag["speakers"].keys()) == {"s1", "s2"}
    balanced = balance_bilingual_clips(clips, enabled=True, max_oversample=2)
    assert sum(1 for c in balanced if c.language == "en") == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_preprocess_manifest.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `preprocess.py`**

Convert raw audio files via `ffmpeg` (if available) or `soundfile` fallback (for WAV/FLAC/OGG); trim leading/trailing silence, normalize peak to `-1.0 dB` (plus optional `ffmpeg` `loudnorm` target `-20 LUFS`), segment with `split_audio_energy_vad`, invoke injected `transcriber` or lazy `faster_whisper.WhisperModel` (`small` on CUDA, `base` on CPU), compute RMS dBFS and `quality_flags`, and persist canonical `manifest.jsonl`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_preprocess_manifest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/datasets/preprocess.py tests/test_preprocess_manifest.py
git commit -m "feat: add audio preprocessing, VAD split, diagnostics, and bilingual balancer"
```

---

### Task 5: Model Adapter Contract, Isolated `uv`/Venv Manager, and `dry_run` Simulator

**Files:**
- Create: `backend/tts_studio/models/__init__.py`, `backend/tts_studio/models/base.py`, `backend/tts_studio/models/env_manager.py`, `backend/tts_studio/models/adapters/__init__.py`, `backend/tts_studio/models/adapters/dry_run.py`
- Test: `tests/test_models_dry_run.py`

**Interfaces:**
- Consumes: `schemas.ClipRecord`, `preprocess.read_manifest`, `preprocess.balance_bilingual_clips`
- Produces:
  - `models/base.py`: `ModelSpec`, `PrepareConfig`, `TrainConfig`, `InferRequest`, `ModelAdapter` (ABC with `spec`, `install_packages(os_name: str)`, `prepare_dataset(canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict`, `build_train_command(venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]`, `build_infer_command(venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path) -> list[str]`), `strip_inline_tags(text: str) -> str`, `emit_jsonl(event: dict) -> None`
  - `models/env_manager.py`: `resolve_venv_python(venv_dir: Path, os_name: str | None = None) -> Path`, `is_env_ready(envs_dir: Path, model_id: str) -> bool`, `read_env_manifest(envs_dir: Path, model_id: str) -> dict | None`, `install_model_env(envs_dir: Path, adapter: ModelAdapter, on_log: Callable, cancel_flag: Path | None = None, runner: Callable | None = None) -> Path`
  - `models/adapters/dry_run.py`: `DryRunAdapter(ModelAdapter)` + runnable `python -m tts_studio.models.adapters.dry_run train|infer ...` emitting real JSONL protocol events (`status`, `metric`, `checkpoint`, `log`), honoring `cancel.flag`, and producing a valid 24 kHz WAV file

- [ ] **Step 1: Write the failing test**

Create `tests/test_models_dry_run.py`:

```python
import json, subprocess, sys
from pathlib import Path
from tts_studio.models.base import strip_inline_tags, PrepareConfig, TrainConfig, InferRequest
from tts_studio.models.env_manager import resolve_venv_python
from tts_studio.models.adapters.dry_run import DryRunAdapter

def test_strip_inline_tags():
    assert strip_inline_tags("Merhaba <laugh> nasılsın? <sigh>") == "Merhaba nasılsın?"

def test_resolve_venv_python_cross_platform(tmp_path):
    assert resolve_venv_python(tmp_path / "env", os_name="nt") == tmp_path / "env" / "Scripts" / "python.exe"
    assert resolve_venv_python(tmp_path / "env", os_name="posix") == tmp_path / "env" / "bin" / "python"

def test_dry_run_train_and_infer_subprocess(tmp_path):
    adapter = DryRunAdapter()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    cfg = TrainConfig(dataset_id="d1", model_id="dry_run", job_dir=job_dir, total_steps=4, save_every=2, learning_rate=1e-4)
    cmd = adapter.build_train_command(Path(sys.executable), job_dir, cfg)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    events = [json.loads(line) for line in proc.stdout.strip().splitlines()]
    assert any(e["type"] == "metric" and e["step"] == 4 for e in events)
    ckpts = [e for e in events if e["type"] == "checkpoint"]
    assert len(ckpts) >= 1
    out_wav = tmp_path / "out.wav"
    infer_cmd = adapter.build_infer_command(Path(sys.executable), Path(ckpts[-1]["path"]), InferRequest(model_id="dry_run", text="Merhaba <laugh>", language="tr"), out_wav)
    subprocess.run(infer_cmd, capture_output=True, text=True, check=True)
    assert out_wav.exists() and out_wav.stat().st_size > 1000
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models_dry_run.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `env_manager.py`, and `adapters/dry_run.py`**

`strip_inline_tags` removes `<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>` and collapses extra spaces. `env_manager.py` uses `uv venv` + `uv pip install` when `uv` is on PATH, falling back to `python -m venv` + `pip`, writes `.ready.json` with installed packages/timestamp, and skips installation for `dry_run`. `dry_run.py` handles `train` (checks `cancel.flag` every step, writes `ckpt-<step>/adapter_meta.json`, emits JSONL metrics/checkpoints/done) and `infer` (generates short frequency-modulated speech-like WAV distinct between base vs fine-tuned checkpoint so A/B comparison is audibly distinguishable).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models_dry_run.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/models/__init__.py backend/tts_studio/models/base.py backend/tts_studio/models/env_manager.py backend/tts_studio/models/adapters/__init__.py backend/tts_studio/models/adapters/dry_run.py tests/test_models_dry_run.py
git commit -m "feat: add model adapter contract, lazy venv manager, and dry-run simulator"
```

---

### Task 6: All 7 Real Lazy TTS Model Adapters, Custom Model Adapter, and Registry

**Files:**
- Create: `backend/tts_studio/models/adapters/voxcpm2.py`, `zonos3_mini.py`, `orpheus_3b.py`, `qwen3_tts.py`, `f5_tts.py`, `xtts_v2.py`, `piper_vits.py`, `custom.py`
- Create: `backend/tts_studio/models/registry.py`
- Test: `tests/test_models_registry_env.py`

**Interfaces:**
- Consumes: `models/base.py`, `storage.StudioStore`, `datasets/preprocess.py`
- Produces:
  - 7 lazy adapters matching Section 5 of the spec (exact IDs: `voxcpm2`, `zonos3_mini`, `orpheus_3b`, `qwen3_tts`, `f5_tts`, `xtts_v2`, `piper_vits`), each declaring `category`, `license`, `commercial_ok`, `default_base_checkpoint`, `sample_rate`, `min_vram_gb`, `recommended_vram_gb`, `windows_support` (`"native"` | `"native_fallback"`), `supports_multi_speaker`, `supports_inline_tags`, `languages`, `emotion_controls_schema`, `install_packages(os_name)`, `prepare_dataset(...)`, `build_train_command(...)`, `build_infer_command(...)`
  - `custom.py`: `CustomModelAdapter(record: dict)` supporting HF/PEFT LoRA config or user CLI command template
  - `registry.py`: `ModelRegistry(store: StudioStore | None = None)` with `list_models(os_name, vram_tier, envs_dir)`, `get_adapter(model_id)`

- [ ] **Step 1: Write the failing test**

Create `tests/test_models_registry_env.py` covering Review Focus #3 (tag preservation vs stripping across all 7 models) and #4 (`piper_vits` single-speaker guard), plus Windows fallbacks and license metadata:

```python
import json, pytest
from tts_studio.models.base import PrepareConfig
from tts_studio.models.registry import ModelRegistry
from tts_studio.datasets.schemas import ClipRecord
from tts_studio.datasets.preprocess import write_manifest

def test_registry_has_all_spec_models_with_accurate_metadata():
    reg = ModelRegistry()
    ids = set(reg.builtin_ids())
    assert ids == {"dry_run", "voxcpm2", "zonos3_mini", "orpheus_3b", "qwen3_tts", "f5_tts", "xtts_v2", "piper_vits"}
    assert reg.get_adapter("xtts_v2").spec.commercial_ok is False
    assert reg.get_adapter("f5_tts").spec.commercial_ok is False
    assert reg.get_adapter("voxcpm2").spec.commercial_ok is True
    assert reg.get_adapter("piper_vits").spec.supports_multi_speaker is False
    assert reg.get_adapter("orpheus_3b").spec.windows_support == "native_fallback"
    assert reg.get_adapter("zonos3_mini").spec.windows_support == "native_fallback"
    assert "unsloth" in " ".join(reg.get_adapter("orpheus_3b").install_packages("posix"))
    assert "unsloth" not in " ".join(reg.get_adapter("orpheus_3b").install_packages("nt"))

def test_inline_tags_preserved_only_for_orpheus(tmp_path):
    mp = tmp_path / "manifest.jsonl"
    write_manifest([ClipRecord(id="c1", dataset_id="d1", audio_path="clips/c1.wav", duration_sec=3.0, sample_rate=24000, text="Merhaba <laugh> nasılsın?", language="tr", emotion="happy", speaker="s1")], mp)
    reg = ModelRegistry()
    orpheus_out = tmp_path / "orpheus"
    reg.get_adapter("orpheus_3b").prepare_dataset(mp, orpheus_out, PrepareConfig(dataset_id="d1"))
    assert "<laugh>" in (orpheus_out / "train.jsonl").read_text(encoding="utf-8")
    for mid in ("voxcpm2", "zonos3_mini", "qwen3_tts", "f5_tts", "xtts_v2", "piper_vits"):
        out = tmp_path / mid
        reg.get_adapter(mid).prepare_dataset(mp, out, PrepareConfig(dataset_id="d1"))
        combined = "\n".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
        assert "<laugh>" not in combined, f"tag leaked in {mid}"

def test_piper_rejects_multi_speaker_without_selection(tmp_path):
    mp = tmp_path / "manifest.jsonl"
    write_manifest([
        ClipRecord(id="c1", dataset_id="d1", audio_path="clips/c1.wav", duration_sec=3.0, sample_rate=22050, text="bir", language="tr", emotion="neutral", speaker="alice"),
        ClipRecord(id="c2", dataset_id="d1", audio_path="clips/c2.wav", duration_sec=3.0, sample_rate=22050, text="iki", language="tr", emotion="neutral", speaker="bob"),
    ], mp)
    piper = ModelRegistry().get_adapter("piper_vits")
    with pytest.raises(ValueError, match="alice"):
        piper.prepare_dataset(mp, tmp_path / "p1", PrepareConfig(dataset_id="d1"))
    res = piper.prepare_dataset(mp, tmp_path / "p2", PrepareConfig(dataset_id="d1", selected_speaker="alice"))
    assert res["clip_count"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models_registry_env.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 7 real adapters, `custom.py`, and `registry.py`**

Important: Zero model weights or heavy packages are imported in the core backend process! Each adapter generates prepared datasets in its upstream format (`voxcpm2`: `train.jsonl` with 48 kHz metadata; `zonos3_mini`: `train.jsonl` with emotion vector mapping; `orpheus_3b`: `train.jsonl` keeping inline tags; `qwen3_tts`: `train.jsonl` with style prompt + Turkish adaptation flag; `f5_tts`: `metadata.csv` for `finetune_cli`; `xtts_v2`: LJSpeech pipe CSV with `language` + `speaker_name`; `piper_vits`: LJSpeech CSV with strict single-speaker check and `.onnx`/`.onnx.json` export command flag) and includes a lightweight self-contained runner stub/script in its module invoked via `python -m tts_studio.models.adapters.<id>` inside that model's isolated venv (emitting JSONL protocol events, honoring `cancel.flag`, and importing heavy frameworks only inside `run_train`/`run_infer`). `orpheus_3b.install_packages("nt")` uses `transformers`, `peft`, `bitsandbytes`, `snac`; `posix` uses `unsloth`, `snac`, `transformers`. `zonos3_mini` sets pure-PyTorch fallback flag on Windows.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models_registry_env.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/models/adapters/voxcpm2.py backend/tts_studio/models/adapters/zonos3_mini.py backend/tts_studio/models/adapters/orpheus_3b.py backend/tts_studio/models/adapters/qwen3_tts.py backend/tts_studio/models/adapters/f5_tts.py backend/tts_studio/models/adapters/xtts_v2.py backend/tts_studio/models/adapters/piper_vits.py backend/tts_studio/models/adapters/custom.py backend/tts_studio/models/registry.py tests/test_models_registry_env.py
git commit -m "feat: add 7 lazy TTS model adapters, custom model support, and registry"
```

---

### Task 7: Two-Lane Job Manager, Cross-Platform Cancellation, SSE Streaming, and Checkpoint Bundles

**Files:**
- Create: `backend/tts_studio/jobs/__init__.py`, `backend/tts_studio/jobs/manager.py`
- Test: `tests/test_jobs_sse_checkpoints.py`

**Interfaces:**
- Consumes: `storage.StudioStore`, `models.registry.ModelRegistry`, `models.env_manager`, `datasets.ingest_url.safe_extract_zip`
- Produces:
  - `GPUConflictError(Exception)` (mapped to HTTP `409 Conflict` in API)
  - `JobManager(store: StudioStore, registry: ModelRegistry, data_dir: Path, envs_dir: Path)` with methods:
    - `submit_gpu_job(job_type: Literal["train", "preprocess"], payload: dict, runner_coro_factory: Callable | None = None) -> JobRecord` (FIFO queue on `gpu_lane`)
    - `submit_io_job(job_type: Literal["model_install", "import_hf", "import_url"], payload: dict, runner_coro_factory: Callable) -> JobRecord` (max 2 concurrent on `io_lane`)
    - `run_sync_synthesize(model_id: str, checkpoint_dir: Path | None, req: InferRequest, uses_gpu: bool) -> SampleRecord` (raises `GPUConflictError` immediately if `train` holds `gpu_lane` and `uses_gpu=True`)
    - `cancel_job(job_id: str) -> JobRecord` (writes `cancel.flag` + cross-platform signal helper `terminate_process_group(proc)`)
    - `stream_events(job_id: str) -> AsyncIterator[dict]` (replays stored `metrics.jsonl`/`logs.jsonl` then tails live events until terminal state)
    - `export_checkpoint_zip(checkpoint_id: str) -> Path` (compact inference weights + auto-generated zero-emoji `MODEL_CARD.md` with base model, languages, license, commercial status; excludes optimizer state)
    - `import_checkpoint_zip(zip_bytes: bytes, model_id: str, name: str) -> CheckpointRecord` (uses `safe_extract_zip`)
    - `push_checkpoint_to_hf(checkpoint_id: str, repo_id: str, hf_token: str, private: bool = True, api_client: Any = None) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/test_jobs_sse_checkpoints.py` covering Review Focus #2 (checkpoint import zip-slip) and #5 (GPU `409` conflict + `cancel.flag` clean stop), plus compact export and `push-hf` `private=True` default:

```python
import asyncio, io, zipfile, pytest
from tts_studio.config import build_settings
from tts_studio.storage import StudioStore
from tts_studio.models.registry import ModelRegistry
from tts_studio.models.base import InferRequest
from tts_studio.jobs.manager import JobManager, GPUConflictError
from tts_studio.datasets.schemas import DatasetCreate, ClipRecord
from tts_studio.datasets.preprocess import write_manifest

@pytest.mark.asyncio
async def test_gpu_conflict_and_dry_run_allowed(tmp_path):
    store = StudioStore(tmp_path / "studio.db"); store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    started = asyncio.Event()
    release = asyncio.Event()
    async def fake_train(ctx):
        started.set()
        await release.wait()
    job = await jm.submit_gpu_job("train", {"model_id": "xtts_v2"}, runner_coro_factory=fake_train)
    await started.wait()
    with pytest.raises(GPUConflictError):
        await jm.run_sync_synthesize("xtts_v2", None, InferRequest(model_id="xtts_v2", text="hi", language="tr"), uses_gpu=True)
    # CPU dry_run must still work while GPU train is active
    sample = await jm.run_sync_synthesize("dry_run", None, InferRequest(model_id="dry_run", text="hi", language="tr"), uses_gpu=False)
    assert sample.audio_path.endswith(".wav")
    release.set()
    await jm.wait_for_job(job.id)

@pytest.mark.asyncio
async def test_cancel_writes_flag_and_stops_job(tmp_path):
    store = StudioStore(tmp_path / "studio.db"); store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    seen_flag = asyncio.Event()
    async def slow_job(ctx):
        while not (ctx.job_dir / "cancel.flag").exists():
            await asyncio.sleep(0.05)
        seen_flag.set()
    job = await jm.submit_gpu_job("train", {"model_id": "dry_run"}, runner_coro_factory=slow_job)
    await asyncio.sleep(0.05)
    await jm.cancel_job(job.id)
    await asyncio.wait_for(seen_flag.wait(), timeout=2.0)
    await jm.wait_for_job(job.id)
    assert store.get_job(job.id).status == "cancelled"

def test_checkpoint_export_excludes_optimizer_and_import_blocks_zip_slip(tmp_path):
    store = StudioStore(tmp_path / "studio.db"); store.init_schema()
    ckdir = tmp_path / "ck1"; ckdir.mkdir()
    (ckdir / "adapter_model.safetensors").write_bytes(b"weights")
    (ckdir / "optimizer.pt").write_bytes(b"huge-opt")
    ckpt = store.create_checkpoint(job_id="j1", model_id="voxcpm2", name="v1", path=str(ckdir), step=100, languages=["tr", "en"], license="Apache-2.0")
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    zpath = jm.export_checkpoint_zip(ckpt.id)
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "adapter_model.safetensors" in names
        assert "MODEL_CARD.md" in names
        assert "optimizer.pt" not in names
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../bad.bin", b"x")
    with pytest.raises(ValueError):
        jm.import_checkpoint_zip(bad_buf.getvalue(), "voxcpm2", "bad")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_jobs_sse_checkpoints.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `jobs/manager.py`**

Implement two-lane asyncio queues (`gpu_lane` concurrency 1, `io_lane` concurrency 2), prevent duplicate concurrent `model_install` for the same `model_id`, stream subprocess stdout line-by-line parsing JSONL events into `logs.jsonl` / `metrics.jsonl` / `checkpoints` table, write `<job_dir>/cancel.flag` and invoke cross-platform termination (`CREATE_NEW_PROCESS_GROUP` + `CTRL_BREAK_EVENT` / `taskkill /T /F` on `nt`; `os.killpg(..., SIGTERM)` / `SIGKILL` on POSIX), skip `optimizer.*` / `scheduler.*` / `*.opt` when exporting ZIPs, generate a zero-emoji `MODEL_CARD.md`, and pass `private=private` (default `True`) to `huggingface_hub.HfApi(token=hf_token).create_repo(...)` without persisting `hf_token`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_jobs_sse_checkpoints.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/jobs/__init__.py backend/tts_studio/jobs/manager.py tests/test_jobs_sse_checkpoints.py
git commit -m "feat: add two-lane job manager, SSE events, cancellation, and checkpoint bundles"
```

---

### Task 8: FastAPI REST/SSE Routes, CLI, Tunnel Helper, and Portable Launchers

**Files:**
- Create: `backend/tts_studio/api/__init__.py`, `system.py`, `datasets.py`, `training.py`, `router.py`
- Create: `backend/tts_studio/main.py`, `backend/tts_studio/cli.py`, `backend/tts_studio/launchers/__init__.py`, `backend/tts_studio/launchers/tunnel.py`
- Create: `notebooks/colab_launcher.ipynb`, `scripts/start_windows.ps1`, `scripts/start_windows.bat`, `scripts/start_runpod.sh`, `docker/Dockerfile`
- Test: `tests/test_api_e2e.py`

**Interfaces:**
- Consumes: `AppSettings`, `probe_hardware`, `create_auth_middleware`, `StudioStore`, `ModelRegistry`, `JobManager`, `datasets/*`
- Produces:
  - `create_app(settings: AppSettings) -> FastAPI` mounting all `/api/v1/...` routes from Spec Section 8 + static SPA fallback serving `backend/tts_studio/static/index.html`
  - All routes:
    - `/api/v1/system/status`, `/api/v1/models`, `/api/v1/models/{model_id}/install`, `/api/v1/models/custom`, `/api/v1/models/custom/{model_id}`
    - `/api/v1/datasets`, `/api/v1/datasets/{id}`, `/api/v1/datasets/{id}/upload`, `/api/v1/datasets/{id}/record-clip`, `/api/v1/datasets/hf/inspect`, `/api/v1/datasets/{id}/import-hf`, `/api/v1/datasets/{id}/import-url`, `/api/v1/datasets/{id}/preprocess`, `/api/v1/datasets/{id}/clips`, `/api/v1/datasets/{id}/clips/{clip_id}`, `/api/v1/datasets/{id}/clips/{clip_id}/audio`, `/api/v1/prompts`
    - `/api/v1/jobs/train`, `/api/v1/jobs`, `/api/v1/jobs/{job_id}`, `/api/v1/jobs/{job_id}/cancel`, `/api/v1/jobs/{job_id}/events`
    - `/api/v1/checkpoints`, `/api/v1/checkpoints/{id}/download`, `/api/v1/checkpoints/import`, `/api/v1/checkpoints/{id}/push-hf`
    - `/api/v1/inference/synthesize`, `/api/v1/samples/{sample_id}/audio`
  - `cli.py`: `main()` parsing `--host`, `--port`, `--data-dir`, `--envs-dir`, `--token`, `--no-auth`, `--tunnel`

- [ ] **Step 1: Write the failing test**

Create `tests/test_api_e2e.py` exercising the full dry-run workflow end-to-end plus Review Focus #4 (`piper_vits` multi-speaker API `422`) and custom model add/delete:

```python
import time
from fastapi.testclient import TestClient
from tts_studio.config import build_settings
from tts_studio.main import create_app

def test_full_dry_run_api_e2e_and_piper_422(tmp_path, tiny_wav_bytes):
    settings = build_settings(data_dir=tmp_path / "data", envs_dir=tmp_path / "envs", host="127.0.0.1", port=7860, token=None, no_auth=True)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/system/status").status_code == 200
        assert len(client.get("/api/v1/models").json()["models"]) == 8
        # Custom model CRUD
        cm = client.post("/api/v1/models/custom", json={"id": "my_tr_lora", "display_name": "My TR LoRA", "base_repo": "org/base", "adapter_type": "hf_peft", "license": "Apache-2.0", "commercial_ok": True, "languages": ["tr"]})
        assert cm.status_code == 201
        assert client.delete("/api/v1/models/custom/my_tr_lora").status_code == 200
        # Create bilingual multi-speaker dataset
        ds = client.post("/api/v1/datasets", json={"name": "demo", "language_mode": "bilingual", "target_languages": ["tr", "en"], "speaker_mode": "multi", "consent_confirmed": True}).json()
        did = ds["id"]
        assert client.post(f"/api/v1/datasets/{did}/upload", files=[("files", ("a.wav", tiny_wav_bytes, "audio/wav")), ("files", ("b.wav", tiny_wav_bytes, "audio/wav"))]).status_code == 200
        prep = client.post(f"/api/v1/datasets/{did}/preprocess", json={"skip_whisper": True}).json()
        for _ in range(40):
            if client.get(f"/api/v1/jobs/{prep['job_id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        clips = client.get(f"/api/v1/datasets/{did}/clips").json()["clips"]
        client.patch(f"/api/v1/datasets/{did}/clips/{clips[0]['id']}", json={"text": "Merhaba <laugh>", "language": "tr", "speaker": "alice"})
        client.patch(f"/api/v1/datasets/{did}/clips/{clips[1]['id']}", json={"text": "Hello world", "language": "en", "speaker": "bob"})
        # Piper multi-speaker guard returns 422 listing speakers
        bad = client.post("/api/v1/jobs/train", json={"dataset_id": did, "model_id": "piper_vits", "preset": "quick"})
        assert bad.status_code == 422 and "alice" in bad.text and "bob" in bad.text
        # Dry-run train completes and produces checkpoint + A/B WAV samples
        tr = client.post("/api/v1/jobs/train", json={"dataset_id": did, "model_id": "dry_run", "preset": "quick", "advanced_config": {"total_steps": 4, "save_every": 2}}).json()
        for _ in range(60):
            if client.get(f"/api/v1/jobs/{tr['job_id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        ckpts = client.get("/api/v1/checkpoints").json()["checkpoints"]
        assert len(ckpts) >= 1
        s_base = client.post("/api/v1/inference/synthesize", json={"model_id": "dry_run", "checkpoint_id": None, "text": "Test", "language": "tr"}).json()
        s_ft = client.post("/api/v1/inference/synthesize", json={"model_id": "dry_run", "checkpoint_id": ckpts[0]["id"], "text": "Test", "language": "tr", "speaker_id": "alice"}).json()
        assert client.get(s_base["audio_url"]).status_code == 200
        assert client.get(s_ft["audio_url"]).status_code == 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api_e2e.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement API routers, `main.py`, `cli.py`, `tunnel.py`, and portable launchers**

Map `GPUConflictError` -> HTTP `409`, `ValueError` from single-speaker check -> HTTP `422` (with `available_speakers` JSON), security/validation `ValueError` -> HTTP `400`, missing resources -> HTTP `404`. Return `{"sample_id": sample.id, "audio_url": f"/api/v1/samples/{sample.id}/audio", "latency_ms": ...}` from `POST /api/v1/inference/synthesize`. Use `sse_starlette.EventSourceResponse` for `/api/v1/jobs/{job_id}/events`. Author portable launchers:
- `notebooks/colab_launcher.ipynb`: valid Jupyter JSON with 3 cells (GPU check + optional Drive mount; install core package from GitHub without Node.js + launch `tts-studio` in background; `serve_kernel_port_as_window(7860)` + optional `cloudflared` quick tunnel printing token URL).
- `scripts/start_windows.ps1` and `scripts/start_windows.bat`: check Python, CUDA GPU, and `ffmpeg` (suggest `winget install Gyan.FFmpeg` if missing), install `.venv` if absent, launch `tts-studio`, open default browser with token URL.
- `scripts/start_runpod.sh` and `docker/Dockerfile`: container-ready GPU launch on port `7860` with `TTS_STUDIO_TOKEN`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api_e2e.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/tts_studio/api/ backend/tts_studio/main.py backend/tts_studio/cli.py backend/tts_studio/launchers/ notebooks/colab_launcher.ipynb scripts/ docker/Dockerfile tests/test_api_e2e.py
git commit -m "feat: add FastAPI REST/SSE API, CLI, and Colab/Windows/Docker launchers"
```

---

### Task 9: Hybrid 4-Step React/TypeScript Studio UI, Static Build, and Browser Preview Capture

**Files:**
- Create: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`, `frontend/index.html`
- Create: `frontend/src/main.tsx`, `frontend/src/App.tsx`, `frontend/src/i18n.ts`, `frontend/src/types.ts`, `frontend/src/api/client.ts`, `frontend/src/styles.css`
- Create: `frontend/src/components/Step1Sources.tsx`, `Step2Prepare.tsx`, `Step3Train.tsx`, `Step4Playground.tsx`
- Build output (committed): `backend/tts_studio/static/`
- Create: `docs/assets/studio-ui-preview.png`

**Interfaces:**
- Consumes: All `/api/v1/...` routes from Task 8
- Produces: Zero-Node runtime static bundle in `backend/tts_studio/static/` and verified live UI screenshot saved at `docs/assets/studio-ui-preview.png`

- [ ] **Step 1: Look up modern web guidance and scaffold Vite React TypeScript frontend**

Look up `modern-web-guidance` (and `web-app-development` if helpful). Create `frontend/` with Vite configured to emit `build.outDir: "../backend/tts_studio/static"` (`emptyOutDir: true`). Keep dependencies minimal (`react`, `react-dom`, `lucide-react` or crisp inline SVG icons — zero emojis in UI chrome).

- [ ] **Step 2: Implement bilingual (`tr` default / `en` toggle) dark studio UI covering all 4 hybrid steps**

- Top bar: App title (`TTS Fine-Tune Studio`), live Hardware & OS badge (e.g. `Colab · T4 16 GB`, `Windows · RTX 4070`, `CPU Dry-Run`), TR/EN language switcher, active job indicator.
- Stepper bar: **1. Veri Kaynağı -> 2. Hazırlık & Etiket -> 3. Küçük Fine-Tune -> 4. Test & Dışa Aktar**.
- `Step1Sources.tsx`: Language mode (`monolingual`/`bilingual`/`multilingual`), speaker mode (`single`/`multi`), consent checkbox, 4 source tabs (Mic + TR/EN/Bilingual guided prompt decks | File/Ready ZIP Upload | Hugging Face 1-Click Presets + Custom Repo Inspect & Streaming Import | External URL/ZIP).
- `Step2Prepare.tsx`: 1-click Auto-Clean & Transcribe, language balance bar with `<15%` / `<1.5 min` warnings, speaker distribution bar (in `multi` mode), interactive clip rows with audio playback, inline text editor, clickable `<laugh>`/`<sigh>`/`<gasp>` chips, canonical emotion dropdown, speaker input, quality flag badges, enable/disable toggle.
- `Step3Train.tsx`: Filterable model cards (Modern Expressive / Classic / Commercial-Only toggle / Colab T4 & Windows badges / lazy Install button), `"+ Kendi Modelini / Checkpoint'ini Ekle"` modal (`POST /api/v1/models/custom`), optional `base_model_override`, 1-click preset summary, collapsible **Gelişmiş Ayarlar** drawer (LoRA rank/alpha, LR, steps/epoch, batch/grad_accum, bilingual balance, Drive save path, resume checkpoint), live SVG loss curve, VRAM meter, SSE log tail, cancel button.
- `Step4Playground.tsx`: Text input, target language, speaker dropdown (multi-speaker), reference clip selector, model-specific emotion/style controls (Orpheus tag chips, ZONOS3 sliders, Qwen3 `lora_scale`, XTTS `temperature`/`speed`, Piper `length_scale`/`noise_scale`), side-by-side **Base vs Fine-Tune A/B Player**, WAV download, Checkpoint ZIP download/import, HF Hub push form (private by default, non-persisted token).

- [ ] **Step 3: Build frontend and verify static bundle**

Run: `npm install && npm run build` (cwd: `frontend/`)
Expected: `backend/tts_studio/static/index.html` and hashed JS/CSS assets created cleanly with zero TypeScript errors.

- [ ] **Step 4: Start local server, verify live UI in `browser` subagent, and save screenshot**

Run `tts-studio --no-auth --port 7860 --data-dir /tmp/tts-demo-data` as daemon (`IsDaemon: true`), delegate to `browser` subagent to open `http://127.0.0.1:7860`, verify all 4 steps render cleanly (zero console errors, model catalog shows all 8 adapters, TR/EN switcher works), and copy the host-verified screenshot from `BROWSER_HOST_FACTS` (`latest_screenshot`) to `docs/assets/studio-ui-preview.png`. Stop the demo server afterward.

- [ ] **Step 5: Commit**

```bash
git add frontend/ backend/tts_studio/static/ docs/assets/studio-ui-preview.png
git commit -m "feat: add 4-step bilingual React studio UI and prebuilt static bundle"
```

---

### Task 10: Open-Source Hero Banner, Zero-Emoji README, Full Verification, and GitHub Release

**Files:**
- Create: `docs/assets/hero-banner.png`
- Create: `README.md`
- Create: `tests/test_github_docs.py`

**Interfaces:**
- Consumes: `docs/assets/studio-ui-preview.png`, `docs/superpowers/specs/2026-12-25-tts-finetune-studio-design.md`, `gh` CLI
- Produces: Public GitHub repository `Aliemreatan/tts-finetune-studio` with clean zero-emoji description, `hero-banner.png`, `studio-ui-preview.png`, and complete zero-emoji `README.md`

- [ ] **Step 1: Generate GitHub hero banner**

Call `generate_image` (AspectRatio `16:9`, ImageName `tts_studio_hero`) for a clean, modern, minimalist dark audio-AI developer banner: glowing subtle waveform lines, sleek typography reading `TTS Fine-Tune Studio` and subtitle `Portable Voice Cloning & Expressive Fine-Tuning`, dark slate/obsidian background with cyan and amber accents, no emojis, no cartoon characters, no device frames. Save/copy the artifact image to `docs/assets/hero-banner.png`.

- [ ] **Step 2: Write automated zero-emoji test (`tests/test_github_docs.py`)**

```python
import re
from pathlib import Path

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)

def test_readme_and_assets_exist_and_have_zero_emojis():
    root = Path(__file__).resolve().parents[1]
    readme = root / "README.md"
    assert readme.exists()
    assert (root / "docs/assets/hero-banner.png").exists()
    assert (root / "docs/assets/studio-ui-preview.png").exists()
    text = readme.read_text(encoding="utf-8")
    assert not EMOJI_RE.search(text), "Unicode emoji found in README.md"
    # Allow URLs/ports/markdown headings; reject obvious :emoji: shortcodes on whitespace boundaries
    code_stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    code_stripped = re.sub(r"https?://\S+", "", code_stripped)
    assert not re.search(r"(^|\s):[a-z][a-z0-9_+-]{2,}:(\s|$)", code_stripped), "Emoji shortcode found in README.md"
    for required in ("VoxCPM 2", "ZONOS3-Mini", "Orpheus TTS 3B", "Qwen3-TTS", "F5-TTS", "XTTS-v2", "Piper", "Google Colab", "Windows", "Apache-2.0", "MIT"):
        assert required in text
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_github_docs.py -v`
Expected: FAIL because `README.md` does not exist yet.

- [ ] **Step 4: Write comprehensive zero-emoji `README.md` (Turkish + English sections)**

Include:
- Centered hero banner `<img src="docs/assets/hero-banner.png" alt="TTS Fine-Tune Studio" width="100%" />`
- Clear Turkish primary description + English summary (`Portable Open-Source TTS Fine-Tuning Studio`)
- Studio UI preview `<img src="docs/assets/studio-ui-preview.png" alt="TTS Fine-Tune Studio Interface" width="100%" />`
- Key capabilities (classic + expressive models, TR/EN/bilingual/multilingual, single + multi-speaker, 4 dataset sources including streaming Hugging Face pull, lazy isolated environments with zero upfront downloads, custom model registration, A/B testing)
- Full model compatibility, license, VRAM, Windows support, and speaker-mode Markdown table
- Quick start instructions for **Google Colab**, **Native Windows 10/11** (`scripts\start_windows.bat` / `.ps1`), **Linux / RunPod / Docker**, and **CPU Dry-Run**
- Consent, ethics, security (`TTS_STUDIO_TOKEN`, SSRF/zip-slip guards, `private=true` HF push), and MIT license note
- Zero emojis anywhere (no Unicode emojis, no `:shortcode:` tokens).

- [ ] **Step 5: Run full test suite and verify clean repository**

Run: `pytest -v`
Expected: ALL tests pass. Verify `git status` and confirm zero model weights (`*.safetensors`, `*.ckpt`, `*.onnx`, `*.wav`) or tokens are tracked.

- [ ] **Step 6: Commit, create public GitHub repository, and push**

```bash
git add docs/assets/hero-banner.png README.md tests/test_github_docs.py
git commit -m "docs: add hero banner, UI preview, and zero-emoji README"
```

Create public GitHub repo with a strictly zero-emoji description via `gh`:
```bash
gh repo create tts-finetune-studio --public --source=. --remote=origin --push --description "Portable open-source TTS fine-tuning and voice cloning studio for Google Colab, Windows, and Linux supporting multilingual, bilingual, single-speaker, and multi-speaker models."
```
Verify repo URL and description via `gh repo view Aliemreatan/tts-finetune-studio --json url,description,isPrivate` (confirm `isPrivate: false` and zero emojis in description).
