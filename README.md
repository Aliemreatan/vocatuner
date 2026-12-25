<p align="center">
  <img src="docs/assets/hero-banner.png" alt="VocaTuner Banner" width="100%" />
</p>

<h1 align="center">VocaTuner</h1>

<p align="center">
  Portable open-source TTS fine-tuning and voice cloning studio for Google Colab, native Windows 10/11, Linux, RunPod, and Docker.
</p>

<p align="center">
  Supports classic lightweight engines and modern expressive multilingual models across monolingual, bilingual (such as Turkish + English), and multilingual workflows, for both single-speaker and multi-speaker voice datasets.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Aliemreatan/vocatuner/blob/main/notebooks/colab_launcher.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
</p>

---

## Interface Preview

<p align="center">
  <img src="docs/assets/studio-ui-preview.png" alt="VocaTuner Studio Interface" width="100%" />
</p>

---

## Overview (English)

**VocaTuner** brings dataset collection, multilingual preprocessing, isolated model environments, live fine-tuning diagnostics, and side-by-side A/B voice comparison into one portable web studio.

Key design principles:

- **Zero upfront weight downloads:** No model weights or model Python environments are pre-downloaded at install time. Each model adapter installs strictly on demand into its own isolated `uv`/venv environment so incompatible PyTorch and Transformers stacks never conflict.
- **Portable across environments:** Runs identically on **Google Colab** (free T4 16 GB, L4 24 GB, A100), **native Windows 10/11** (PowerShell and BAT launchers without requiring WSL2 or Docker), **Linux**, **RunPod**, **Kaggle**, and **CPU-only** systems (Piper inference and full dry-run verification).
- **Zero runtime Node.js requirement:** The React + TypeScript interface is prebuilt and committed inside `backend/vocatuner/static/`, served directly by FastAPI on port `7860`.
- **Monolingual, bilingual, and multilingual:** Built-in language balance diagnostics and optional minority-language oversampling (2x cap) for bilingual pairs such as Turkish and English.
- **Single-speaker and multi-speaker datasets:** Datasets declare `speaker_mode` (`single` or `multi`). Six of the seven real model adapters support multi-speaker training; single-speaker-only `Piper (VITS)` prompts you to choose one target speaker if given a multi-speaker dataset.
- **4 dataset ingestion paths:**
  1. Guided browser microphone recording with built-in Turkish, English, and bilingual prompt decks.
  2. Multi-file audio upload (`WAV`, `MP3`, `FLAC`, `OGG`, `M4A`) or ready LJSpeech / `manifest.jsonl` ZIP import.
  3. One-click **Hugging Face** streaming import (`streaming=True` with strict `max_clips` and `max_minutes` caps, plus schema inspection before download) and curated TR/EN presets.
  4. Direct external audio or archive URL download (`.zip` / `.tar.gz`) with magic-byte checks, size limits, zip-slip/symlink blocking, and SSRF protection.
- **User-extensible model catalog:** Override any built-in base checkpoint with a community Hugging Face repo ID (`base_model_override`), or register custom HF/PEFT LoRA or CLI command-template models directly from the UI without modifying source code.
- **Two-lane job scheduler:** Single active GPU lane (`train`, GPU `preprocess`, sync GPU `synthesize`) with FIFO queueing and immediate `409 Conflict` feedback during training; separate I/O lane (up to 2 concurrent jobs) for environment setup and dataset downloads.
- **Live monitoring and A/B testing:** Server-Sent Events (SSE) stream live loss curves, VRAM metrics, checkpoints, and logs. Compare base zero-shot output against fine-tuned checkpoints side-by-side, export compact inference ZIP bundles with auto-generated `MODEL_CARD.md`, import checkpoints into fresh sessions, or push to Hugging Face Hub (`private=true` by default).

---

## Genel Bakış (Türkçe)

**VocaTuner**, hem eski/klasik ve hafif hem de yeni nesil duygulu açık kaynak Text-to-Speech (TTS) modellerini küçük ses verileriyle fine-tune ederek kendi sesinizi veya izinli başka sesleri klonlamanızı sağlayan taşınabilir bir web stüdyosudur.

- **Sıfır ön-indirme:** Kurulum sırasında hiçbir model ağırlığı veya ağır Python ortamı indirilmez. Her model yalnızca seçildiğinde kendi izole sanal ortamına (`uv`/venv) kurulur; kütüphane sürümleri birbirini bozmaz.
- **Google Colab ve yerel Windows desteği:** Tek hücreli Colab notebook'u, yerel Windows 10/11 için `scripts\start_windows.bat` / `.ps1` başlatıcıları ve Linux/RunPod/Docker kurulumu hazır gelir. Çalışma zamanında Node.js gerekmez.
- **Türkçe, İngilizce ve çok dilli:** Tek dilli, iki dilli (ör. TR + EN) ve çok dilli veri seti yönetimi, otomatik dil dağılım çubuğu ve azınlık dil dengeleme (2x üst sınır) desteklenir.
- **Tek ve çoklu konuşmacı:** Hem tek konuşmacılı hem çok konuşmacılı eğitim desteklenir. Yalnızca tek konuşmacılı çalışan Piper seçildiğinde arayüz sizden hedef konuşmacı seçmenizi ister.
- **4 veri kaynağı:** Kılavuzlu mikrofon kaydı (TR, EN ve iki dilli okuma metinleri), yerel ses/ZIP yükleme, **Hugging Face streaming** (hazır Türkçe/İngilizce/duygulu veri setleri ve özel repo ile şema önizleme), ve güvenli harici URL/arşiv indirme.
- **Kullanıcı tarafından model ekleme:** Mevcut modellerde `base_model_override` ile topluluk checkpoint'leri kullanabilir veya arayüzden kendi özel HF/PEFT ya da CLI şablonlu modelinizi ekleyebilirsiniz.
- **Canlı izleme ve A/B test:** Canlı loss grafiği, VRAM göstergesi, güvenli durdurma (`cancel.flag` + işletim sistemi sinyalleri), Taban Model vs Fine-Tune yan yana dinleme, kompakt checkpoint ZIP indir/içe aktar ve gizli (`private=true`) Hugging Face Hub yükleme.

---

## Supported Model Catalog

Zero weights are bundled. Environments and checkpoints download strictly on demand when you prepare or run a model.

| Model ID | Display Name | Category | License | Commercial OK | Min / Rec VRAM | Windows Support | Multi-Speaker | Inline Tags | Notable Languages |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `voxcpm2` | VoxCPM 2 | Modern Expressive | Apache-2.0 | Yes | 20 GB / 24 GB | native | Yes | No | 30 langs incl. TR, EN |
| `zonos3_mini` | ZONOS3-Mini (0.8B) | Modern Expressive | Apache-2.0 | Yes | 12 GB / 16 GB (T4) | native_fallback (pure PyTorch) | Yes | No | 22 langs incl. TR, EN |
| `orpheus_3b` | Orpheus TTS 3B | Modern Expressive | Apache-2.0 | Yes | 14 GB / 24 GB (T4 4-bit) | native_fallback (PEFT + bitsandbytes) | Yes | Yes (`<laugh>`, `<sigh>`, etc.) | EN + multilingual / TR fine-tune |
| `qwen3_tts` | Qwen3-TTS 1.7B Base | Modern Expressive | Apache-2.0 | Yes | 16 GB / 24 GB | native | Yes | No | 10 base langs (TR needs adaptation) |
| `f5_tts` | F5-TTS (v1 Base) | Modern Expressive | MIT code / CC-BY-NC weights | No | 12 GB / 24 GB (T4) | native | Yes | No | EN, ZH + bilingual (`finetune_cli`) |
| `xtts_v2` | Coqui XTTS-v2 | Classic / Legacy | Coqui Public License | No | 12 GB / 16 GB (T4) | native | Yes | No | 17 native langs incl. TR, EN |
| `piper_vits` | Piper (VITS) | Classic / Lightweight | GPL-3.0 | No (copyleft) | 8 GB train / CPU infer | native | No (single only) | No | Many via `espeak-ng` incl. TR, EN |
| `dry_run` | Demo / Dry-Run Simulator | CPU Verification | MIT (Internal) | Yes | CPU only | native | Yes | Yes | Any (synthetic WAV test loop) |

Inline paralinguistic tags (`<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`) are preserved for `orpheus_3b` and `dry_run`, and automatically stripped for all other adapters so incompatible models do not read raw bracket tags aloud.

---

## Architecture

```text
[Browser: Prebuilt React/TS Studio UI]
              |
              |  HTTP + SSE (Single Port 7860, Token Cookie Auth)
              v
[FastAPI Core Backend (vocatuner)]
  |-- SQLite (studio.db): datasets, clips, jobs, checkpoints, samples, custom_models
  |-- Dataset Pipeline: Mic / Upload / HF Streaming (capped) / SSRF-safe URL + Preprocess
  |-- Two-Lane Job Manager:
  |     |-- gpu_lane (1 active): train, GPU preprocess, sync GPU synthesize (409 on train conflict)
  |     |-- io_lane (max 2): lazy uv/venv model install, HF import, URL fetch
  |
  +-- Isolated Subprocess Runners (stdout JSONL protocol + cancel.flag + OS signals)
        |-- /tmp/vocatuner-envs/voxcpm2        (Colab ephemeral disk)
        |-- /tmp/vocatuner-envs/orpheus_3b
        |-- /tmp/vocatuner-envs/zonos3_mini
        |-- ... (created only when selected)
```

---

## Quick Start

### 1. Google Colab (Recommended Free/Cloud GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliemreatan/vocatuner/blob/main/notebooks/colab_launcher.ipynb)

Open [`notebooks/colab_launcher.ipynb`](notebooks/colab_launcher.ipynb) in Google Colab and run its 3 cells in order:

1. Check your GPU (`T4`, `L4`, `A100`) and optionally mount Google Drive for persistent datasets and checkpoints.
2. Install `ffmpeg`, `espeak-ng`, `uv`, and `vocatuner[audio]` (no Node.js and no upfront model weights).
3. Launch the studio UI via Colab port proxy or optional `cloudflared` quick tunnel using the generated access token.

Isolated model virtual environments live in `/tmp/vocatuner-envs` on Colab so they never consume your Google Drive storage quota.

### 2. Native Windows 10/11 (PowerShell or CMD)

Requirements: Python 3.10-3.12, NVIDIA GPU drivers (optional for CPU dry-run/Piper), and `ffmpeg` (`winget install Gyan.FFmpeg`).

```powershell
git clone https://github.com/Aliemreatan/vocatuner.git
cd vocatuner
.\scripts\start_windows.bat
```

Or directly via PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1
```

The launcher checks Python/CUDA/`ffmpeg`, sets up `.venv`, installs `vocatuner[audio]`, starts the server on `127.0.0.1:7860`, and opens your browser.

### 3. Linux / RunPod / Local Development

```bash
git clone https://github.com/Aliemreatan/vocatuner.git
cd vocatuner
uv venv .venv
uv pip install --python .venv/bin/python -e ".[audio,dev]"
.venv/bin/vocatuner --host 127.0.0.1 --port 7860 --no-auth
```

For RunPod or remote GPU hosts:

```bash
./scripts/start_runpod.sh
```

Or with Docker:

```bash
docker build -f docker/Dockerfile -t vocatuner .
docker run --gpus all -p 7860:7860 -e VOCATUNER_TOKEN=change-me vocatuner
```

### 4. CPU Dry-Run Verification (No GPU Required)

You can run the entire 4-step workflow end-to-end on CPU using the built-in `dry_run` simulator and run the automated test suite:

```bash
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

---

## Security, Privacy, and Responsible Use

- **Voice consent gate:** Creating or importing a dataset requires explicit confirmation that you own the voice or have permission to train and clone it (`consent_confirmed=true`).
- **Single-user token authentication:** Local binds default to `127.0.0.1`. Public binds (`0.0.0.0`, Colab tunnel, RunPod) enforce a random or configured access token (`VOCATUNER_TOKEN`) exchanged via `?token=` into an `HttpOnly`, `SameSite=Lax` session cookie so browser `EventSource` SSE connections work without extra headers.
- **No persisted Hugging Face tokens:** Tokens supplied for gated dataset inspection/import or checkpoint upload are held in memory for the single request and are never written to SQLite, job logs, or disk.
- **Private uploads by default:** Pushing a checkpoint to Hugging Face Hub creates repositories with `private=true` unless explicitly unchecked.
- **URL and archive hardening:** External URL ingestion accepts direct `http`/`https` public audio files and `.zip`/`.tar.gz` archives only (no `yt-dlp`). Downloads enforce a `500 MB` default cap, magic-byte validation, zip-slip/symlink/hardlink rejection, and private/loopback/link-local SSRF blocking.

---

## Curated Hugging Face Dataset Presets

- `atasoglu/turkish-emotional-speech-11h` — Turkish emotional speech
- `serdarcaglar/turkish-tts-audiobooks` — Turkish audiobook narration
- `MrDragonFox/Elise` — English expressive speech with inline tags (`<laugh>`, `<sigh>`)
- `keithito/lj_speech` — English classic single-speaker corpus

All Hugging Face imports always run with `streaming=True` and stop immediately when `max_clips` (default `200`) or `max_minutes` (default `15`) is reached.

---

## Development

To rebuild the frontend after modifying `frontend/src/`:

```bash
cd frontend
npm install
npm run build
```

Vite writes the compiled static bundle directly into `backend/vocatuner/static/`, which is committed to Git so end users never need Node.js.

---

## License

VocaTuner source code is released under the [MIT License](LICENSE). Individual third-party TTS models, base checkpoints, and datasets retain their own upstream licenses (listed in the model catalog table above and inside every exported checkpoint's `MODEL_CARD.md`).
