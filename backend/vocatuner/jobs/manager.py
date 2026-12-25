"""Two-lane asyncio job manager with cross-platform cancellation, SSE replay, and checkpoint bundles."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Literal

from vocatuner.datasets.ingest_url import safe_extract_zip, sanitize_filename
from vocatuner.datasets.schemas import CheckpointRecord, JobRecord, SampleRecord
from vocatuner.models.base import InferRequest
from vocatuner.models.env_manager import is_env_ready, resolve_venv_python
from vocatuner.models.registry import ModelRegistry
from vocatuner.storage import StudioStore

TERMINAL_STATES = {"completed", "failed", "cancelled"}
_SKIP_EXPORT_PATTERNS = ("optimizer.", "scheduler.", "rng_state", ".opt", "training_args.bin")


class GPUConflictError(RuntimeError):
    """Raised when synchronous GPU inference is requested while training occupies gpu_lane."""


@dataclass
class JobContext:
    job_id: str
    job_dir: Path
    cancel_flag: Path
    emit: Callable[[dict[str, Any]], Awaitable[None]]
    update_progress: Callable[[float], None]
    process: subprocess.Popen[str] | None = None
    cancelled: bool = False
    _extra: dict[str, Any] = field(default_factory=dict)


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def spawn_managed_process(cmd: list[str]) -> subprocess.Popen[str]:
    """Spawn a subprocess in its own process group on Windows or POSIX."""
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "env": _subprocess_env(),
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def terminate_process_group(proc: subprocess.Popen[str], timeout_sec: float = 4.0) -> None:
    """Gracefully terminate a managed process group on Windows or POSIX, escalating if needed."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError, ValueError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=timeout_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, ProcessLookupError, ValueError):
        try:
            proc.kill()
        except OSError:
            pass


def _should_skip_export(filename: str) -> bool:
    low = filename.lower()
    return any(low.startswith(p) or low.endswith(p) for p in _SKIP_EXPORT_PATTERNS)


def build_model_card(ckpt: CheckpointRecord) -> str:
    """Generate a concise, strictly zero-emoji MODEL_CARD.md for exported checkpoints."""
    langs = ", ".join(ckpt.languages) if ckpt.languages else "unspecified"
    spks = ", ".join(ckpt.speakers) if ckpt.speakers else "single"
    return (
        f"# {ckpt.name}\n\n"
        f"Exported by VocaTuner.\n\n"
        f"- Model ID: `{ckpt.model_id}`\n"
        f"- Training Step: `{ckpt.step}`\n"
        f"- Languages: `{langs}`\n"
        f"- Speakers: `{spks}`\n"
        f"- Base License: `{ckpt.license}`\n\n"
        f"## Responsible Use\n\n"
        f"Ensure you have explicit permission from the speaker before using or redistributing cloned voice weights. "
        f"Review the base model license (`{ckpt.license}`) before any commercial deployment.\n"
    )


class JobManager:
    """Coordinates single-GPU FIFO jobs, <=2 concurrent I/O jobs, SSE streams, and checkpoint bundles."""

    def __init__(
        self,
        store: StudioStore,
        registry: ModelRegistry,
        data_dir: Path,
        envs_dir: Path,
    ) -> None:
        self.store = store
        self.registry = registry
        self.data_dir = Path(data_dir)
        self.envs_dir = Path(envs_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "jobs").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "samples").mkdir(parents=True, exist_ok=True)

        self._gpu_lock = asyncio.Lock()
        self._active_gpu_job_id: str | None = None
        self._active_gpu_job_type: str | None = None
        self._io_sem = asyncio.Semaphore(2)
        self._installing_models: set[str] = set()
        self._contexts: dict[str, JobContext] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    def job_dir(self, job_id: str) -> Path:
        d = self.data_dir / "jobs" / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _persist_event(self, job_dir: Path, event: dict[str, Any]) -> None:
        ev_type = event.get("type", "log")
        target = job_dir / ("metrics.jsonl" if ev_type == "metric" else "logs.jsonl")
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    async def _publish(self, job_id: str, job_dir: Path, event: dict[str, Any]) -> None:
        self._persist_event(job_dir, event)
        for q in list(self._subscribers.get(job_id, [])):
            await q.put(event)

    def _make_context(self, job: JobRecord) -> JobContext:
        jdir = self.job_dir(job.id)
        flag = jdir / "cancel.flag"

        async def _emit(ev: dict[str, Any]) -> None:
            await self._publish(job.id, jdir, ev)

        def _prog(val: float) -> None:
            self.store.update_job(job.id, progress=round(max(0.0, min(1.0, val)), 4))

        ctx = JobContext(job_id=job.id, job_dir=jdir, cancel_flag=flag, emit=_emit, update_progress=_prog)
        self._contexts[job.id] = ctx
        return ctx

    def active_gpu_summary(self) -> dict[str, Any]:
        return {
            "busy": self._active_gpu_job_id is not None,
            "job_id": self._active_gpu_job_id,
            "job_type": self._active_gpu_job_type,
        }

    async def submit_gpu_job(
        self,
        job_type: Literal["train", "preprocess"],
        payload: dict[str, Any],
        runner_coro_factory: Callable[[JobContext], Awaitable[None]],
    ) -> JobRecord:
        job = self.store.create_job(
            job_type=job_type,
            lane="gpu_lane",
            model_id=payload.get("model_id"),
            dataset_id=payload.get("dataset_id"),
            payload=payload,
        )
        ctx = self._make_context(job)

        async def _runner() -> None:
            async with self._gpu_lock:
                if ctx.cancelled or ctx.cancel_flag.exists():
                    self.store.update_job(job.id, status="cancelled")
                    await ctx.emit({"type": "status", "stage": "cancelled", "message": "Cancelled before start."})
                    return
                self._active_gpu_job_id = job.id
                self._active_gpu_job_type = job_type
                self.store.update_job(job.id, status="running")
                try:
                    await runner_coro_factory(ctx)
                    if ctx.cancelled or ctx.cancel_flag.exists():
                        self.store.update_job(job.id, status="cancelled")
                        await ctx.emit({"type": "status", "stage": "cancelled", "message": "Job cancelled."})
                    else:
                        self.store.update_job(job.id, status="completed", progress=1.0)
                        await ctx.emit({"type": "status", "stage": "done", "message": "Job completed."})
                except Exception as exc:
                    if ctx.cancelled or ctx.cancel_flag.exists():
                        self.store.update_job(job.id, status="cancelled")
                        await ctx.emit({"type": "status", "stage": "cancelled", "message": "Job cancelled."})
                    else:
                        self.store.update_job(job.id, status="failed", error_message=str(exc))
                        await ctx.emit({"type": "error", "code": "UNKNOWN", "message": str(exc), "hint": "Check logs.jsonl for details."})
                finally:
                    self._active_gpu_job_id = None
                    self._active_gpu_job_type = None

        self._tasks[job.id] = asyncio.create_task(_runner())
        return self.store.get_job(job.id) or job

    async def submit_io_job(
        self,
        job_type: Literal["model_install", "import_hf", "import_url"],
        payload: dict[str, Any],
        runner_coro_factory: Callable[[JobContext], Awaitable[None]],
    ) -> JobRecord:
        model_id = payload.get("model_id")
        if job_type == "model_install" and model_id:
            if model_id in self._installing_models:
                raise ValueError(f"Model '{model_id}' is already installing.")
            self._installing_models.add(model_id)

        job = self.store.create_job(
            job_type=job_type,
            lane="io_lane",
            model_id=model_id,
            dataset_id=payload.get("dataset_id"),
            payload=payload,
        )
        ctx = self._make_context(job)

        async def _runner() -> None:
            try:
                async with self._io_sem:
                    if ctx.cancelled or ctx.cancel_flag.exists():
                        self.store.update_job(job.id, status="cancelled")
                        await ctx.emit({"type": "status", "stage": "cancelled", "message": "Cancelled before start."})
                        return
                    self.store.update_job(job.id, status="running")
                    await runner_coro_factory(ctx)
                    if ctx.cancelled or ctx.cancel_flag.exists():
                        self.store.update_job(job.id, status="cancelled")
                        await ctx.emit({"type": "status", "stage": "cancelled", "message": "Job cancelled."})
                    else:
                        self.store.update_job(job.id, status="completed", progress=1.0)
                        await ctx.emit({"type": "status", "stage": "done", "message": "Job completed."})
            except Exception as exc:
                if ctx.cancelled or ctx.cancel_flag.exists():
                    self.store.update_job(job.id, status="cancelled")
                    await ctx.emit({"type": "status", "stage": "cancelled", "message": "Job cancelled."})
                else:
                    self.store.update_job(job.id, status="failed", error_message=str(exc))
                    await ctx.emit({"type": "error", "code": "UNKNOWN", "message": str(exc), "hint": "Check logs.jsonl."})
            finally:
                if job_type == "model_install" and model_id:
                    self._installing_models.discard(model_id)

        self._tasks[job.id] = asyncio.create_task(_runner())
        return self.store.get_job(job.id) or job

    async def run_subprocess_job(
        self,
        ctx: JobContext,
        cmd: list[str],
        model_id: str,
        languages: list[str] | None = None,
        speakers: list[str] | None = None,
        license_name: str = "Unknown",
    ) -> None:
        """Execute an isolated adapter subprocess and translate JSONL stdout lines into job events/checkpoints."""
        loop = asyncio.get_running_loop()
        proc = spawn_managed_process(cmd)
        ctx.process = proc

        def _read_stream() -> int:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or "type" not in event:
                        event = {"type": "log", "level": "info", "message": line}
                except json.JSONDecodeError:
                    event = {"type": "log", "level": "info", "message": line}

                if event.get("type") == "metric" and event.get("total_steps"):
                    ctx.update_progress(float(event.get("step", 0)) / max(float(event["total_steps"]), 1.0))
                if event.get("type") == "checkpoint" and event.get("path"):
                    step = int(event.get("step", 0))
                    self.store.create_checkpoint(
                        job_id=ctx.job_id,
                        model_id=model_id,
                        name=f"{model_id}-step-{step}",
                        path=str(event["path"]),
                        step=step,
                        languages=languages or [],
                        speakers=speakers or [],
                        license=license_name,
                    )
                asyncio.run_coroutine_threadsafe(ctx.emit(event), loop).result(timeout=5.0)
                if event.get("type") == "error":
                    ctx._extra["last_error"] = event.get("message", "Subprocess error")
            return proc.wait()

        rc = await asyncio.to_thread(_read_stream)
        ctx.process = None
        if ctx.cancelled or ctx.cancel_flag.exists():
            return
        if rc != 0:
            raise RuntimeError(ctx._extra.get("last_error") or f"Subprocess exited with code {rc}")

    async def run_sync_synthesize(
        self,
        model_id: str,
        checkpoint_dir: Path | None,
        request: InferRequest,
        uses_gpu: bool,
        wait_timeout_sec: float = 30.0,
    ) -> SampleRecord:
        """Run synchronous inference; immediately raise GPUConflictError if training occupies gpu_lane."""
        if uses_gpu:
            if self._active_gpu_job_type == "train":
                raise GPUConflictError("GPU training is currently active. Stop training or test on CPU (dry_run / piper_vits).")
            try:
                await asyncio.wait_for(self._gpu_lock.acquire(), timeout=wait_timeout_sec)
            except asyncio.TimeoutError as exc:
                raise GPUConflictError("GPU is busy with another task. Please try again shortly.") from exc

        try:
            from vocatuner.models.base import strip_inline_tags

            adapter = self.registry.get_adapter(model_id)
            if not adapter.spec.supports_inline_tags:
                request = request.model_copy(update={"text": strip_inline_tags(request.text)})
            if model_id == "dry_run":
                venv_py = Path(sys.executable)
            elif is_env_ready(self.envs_dir, model_id):
                venv_py = resolve_venv_python(self.envs_dir / model_id)
            else:
                raise RuntimeError(f"Model environment for '{model_id}' is not installed yet.")

            sample_id = f"smp_{uuid.uuid4().hex[:10]}"
            out_wav = self.data_dir / "samples" / f"{sample_id}.wav"
            cmd = adapter.build_infer_command(venv_py, checkpoint_dir, request, out_wav)
            t0 = time.perf_counter()

            def _exec() -> tuple[int, str]:
                proc = spawn_managed_process(cmd)
                try:
                    out, _ = proc.communicate(timeout=180)
                    return proc.returncode, out or ""
                except subprocess.TimeoutExpired as exc:
                    terminate_process_group(proc)
                    raise RuntimeError("Synthesis timed out after 180 seconds.") from exc

            rc, output = await asyncio.to_thread(_exec)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if rc != 0 or not out_wav.exists():
                raise RuntimeError(f"Synthesis failed (exit {rc}): {output[-400:]}")
            return self.store.create_sample(
                model_id=model_id,
                checkpoint_id=request.checkpoint_id,
                text=request.text,
                language=request.language,
                speaker_id=request.speaker_id,
                audio_path=str(out_wav),
                latency_ms=latency_ms,
            )
        finally:
            if uses_gpu and self._gpu_lock.locked():
                self._gpu_lock.release()

    def _graceful_stop_process(self, proc: subprocess.Popen[str], grace_sec: float = 2.0) -> None:
        deadline = time.monotonic() + grace_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        terminate_process_group(proc)

    async def cancel_job(self, job_id: str) -> JobRecord:
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Unknown job: {job_id}")
        ctx = self._contexts.get(job_id)
        if ctx:
            ctx.cancelled = True
            ctx.cancel_flag.write_text("cancel", encoding="utf-8")
            if ctx.process is not None:
                await asyncio.to_thread(self._graceful_stop_process, ctx.process)
        else:
            flag = self.job_dir(job_id) / "cancel.flag"
            flag.write_text("cancel", encoding="utf-8")
        if job.status == "queued":
            self.store.update_job(job_id, status="cancelled")
        return self.store.get_job(job_id) or job

    async def wait_for_job(self, job_id: str, timeout: float = 15.0) -> None:
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(task, timeout=timeout)

    async def shutdown(self) -> None:
        for ctx in list(self._contexts.values()):
            ctx.cancelled = True
            try:
                ctx.cancel_flag.write_text("cancel", encoding="utf-8")
            except OSError:
                pass
            if ctx.process is not None:
                await asyncio.to_thread(terminate_process_group, ctx.process, 2.0)
        tasks = list(self._tasks.values())
        if tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)
            except asyncio.TimeoutError:
                for t in tasks:
                    t.cancel()

    async def stream_events(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Replay persisted JSONL events then yield live events until job hits a terminal state."""
        jdir = self.job_dir(job_id)
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(q)
        try:
            for fname in ("logs.jsonl", "metrics.jsonl"):
                fpath = jdir / fname
                if fpath.exists():
                    for line in fpath.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            try:
                                yield json.loads(line)
                            except json.JSONDecodeError:
                                continue

            job = self.store.get_job(job_id)
            if job and job.status in TERMINAL_STATES:
                return

            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=1.0)
                    yield ev
                    if ev.get("type") == "status" and ev.get("stage") in ("done", "cancelled"):
                        break
                    if ev.get("type") == "error":
                        break
                except asyncio.TimeoutError:
                    job = self.store.get_job(job_id)
                    if not job or job.status in TERMINAL_STATES:
                        break
        finally:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    def export_checkpoint_zip(self, checkpoint_id: str) -> Path:
        """Create a compact inference-only ZIP bundle with MODEL_CARD.md (excluding optimizer states)."""
        ckpt = self.store.get_checkpoint(checkpoint_id)
        if not ckpt:
            raise KeyError(f"Unknown checkpoint: {checkpoint_id}")
        src_dir = Path(ckpt.path)
        if not src_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {src_dir}")
        export_dir = self.data_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        out_zip = export_dir / f"{sanitize_filename(ckpt.id)}_{sanitize_filename(ckpt.name)}.zip"
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(src_dir.rglob("*")):
                if item.is_file() and not _should_skip_export(item.name):
                    zf.write(item, arcname=str(item.relative_to(src_dir)))
            zf.writestr("MODEL_CARD.md", build_model_card(ckpt))
        return out_zip

    def import_checkpoint_zip(self, zip_bytes: bytes, model_id: str, name: str) -> CheckpointRecord:
        """Safely import a previously exported checkpoint ZIP bundle into local storage."""
        dest_root = self.data_dir / "imported_checkpoints" / f"imp_{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as tmp:
            zp = Path(tmp) / "ckpt.zip"
            zp.write_bytes(zip_bytes)
            safe_extract_zip(zp, dest_root)
        license_name = "Unknown"
        try:
            license_name = self.registry.get_adapter(model_id).spec.license
        except KeyError:
            pass
        return self.store.create_checkpoint(
            job_id="imported",
            model_id=model_id,
            name=sanitize_filename(name),
            path=str(dest_root),
            step=0,
            languages=[],
            speakers=[],
            license=license_name,
        )

    def push_checkpoint_to_hf(
        self,
        checkpoint_id: str,
        repo_id: str,
        hf_token: str,
        private: bool = True,
        api_client: Any = None,
    ) -> str:
        """Upload a compact inference checkpoint bundle to Hugging Face Hub (private=True default, token never persisted)."""
        if not hf_token:
            raise ValueError("A Hugging Face write token is required for upload.")
        ckpt = self.store.get_checkpoint(checkpoint_id)
        if not ckpt:
            raise KeyError(f"Unknown checkpoint: {checkpoint_id}")
        zpath = self.export_checkpoint_zip(checkpoint_id)
        api = api_client
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "bundle"
            safe_extract_zip(zpath, stage_dir)
            api.upload_folder(folder_path=str(stage_dir), repo_id=repo_id, repo_type="model")
        return f"https://huggingface.co/{repo_id}"
