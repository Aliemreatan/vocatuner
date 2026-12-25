"""SQLite storage repository for VocaTuner datasets, clips, jobs, checkpoints, samples, and custom models."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from vocatuner.datasets.schemas import (
    CheckpointRecord,
    ClipRecord,
    DatasetCreate,
    DatasetRecord,
    JobRecord,
    SampleRecord,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class StudioStore:
    """Thread-safe SQLite repository backed by studio.db."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    language_mode TEXT NOT NULL,
                    target_languages TEXT NOT NULL,
                    speaker_mode TEXT NOT NULL,
                    default_speaker TEXT NOT NULL,
                    consent_confirmed INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clips (
                    id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    enabled INTEGER NOT NULL,
                    quality_flags TEXT NOT NULL,
                    PRIMARY KEY (dataset_id, id),
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    lane TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_id TEXT,
                    dataset_id TEXT,
                    payload TEXT NOT NULL,
                    progress REAL NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    languages TEXT NOT NULL,
                    speakers TEXT NOT NULL,
                    license TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS samples (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    checkpoint_id TEXT,
                    text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    speaker_id TEXT,
                    audio_path TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS custom_models (
                    id TEXT PRIMARY KEY,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_dataset(self, req: DatasetCreate) -> DatasetRecord:
        did = _new_id("ds")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (id, name, language_mode, target_languages, speaker_mode, default_speaker, consent_confirmed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    req.name,
                    req.language_mode,
                    json.dumps(req.target_languages),
                    req.speaker_mode,
                    req.default_speaker,
                    1 if req.consent_confirmed else 0,
                    now,
                ),
            )
        return self.get_dataset(did)  # type: ignore[return-value]

    def _row_to_dataset(self, row: sqlite3.Row, clip_count: int = 0, total_dur: float = 0.0) -> DatasetRecord:
        return DatasetRecord(
            id=row["id"],
            name=row["name"],
            language_mode=row["language_mode"],
            target_languages=json.loads(row["target_languages"]),
            speaker_mode=row["speaker_mode"],
            default_speaker=row["default_speaker"],
            consent_confirmed=bool(row["consent_confirmed"]),
            created_at=row["created_at"],
            clip_count=clip_count,
            total_duration_sec=round(float(total_dur), 2),
        )

    def list_datasets(self) -> list[DatasetRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS clip_count, COALESCE(SUM(c.duration_sec), 0.0) AS total_dur
                FROM datasets d
                LEFT JOIN clips c ON c.dataset_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [self._row_to_dataset(r, r["clip_count"], r["total_dur"]) for r in rows]

    def get_dataset(self, dataset_id: str) -> DatasetRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS clip_count, COALESCE(SUM(c.duration_sec), 0.0) AS total_dur
                FROM datasets d
                LEFT JOIN clips c ON c.dataset_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (dataset_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_dataset(row, row["clip_count"], row["total_dur"])

    def update_dataset(self, dataset_id: str, patch: dict[str, Any]) -> DatasetRecord | None:
        allowed = {"name", "language_mode", "target_languages", "speaker_mode", "default_speaker"}
        updates = {k: v for k, v in patch.items() if k in allowed and v is not None}
        if not updates:
            return self.get_dataset(dataset_id)
        sets = []
        vals: list[Any] = []
        for k, v in updates.items():
            sets.append(f"{k} = ?")
            vals.append(json.dumps(v) if k == "target_languages" else v)
        vals.append(dataset_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE datasets SET {', '.join(sets)} WHERE id = ?", vals)
        return self.get_dataset(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cur.rowcount > 0

    def upsert_clip(self, clip: ClipRecord) -> ClipRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO clips (id, dataset_id, audio_path, duration_sec, sample_rate, text, language, emotion, speaker, enabled, quality_flags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id, id) DO UPDATE SET
                    audio_path = excluded.audio_path,
                    duration_sec = excluded.duration_sec,
                    sample_rate = excluded.sample_rate,
                    text = excluded.text,
                    language = excluded.language,
                    emotion = excluded.emotion,
                    speaker = excluded.speaker,
                    enabled = excluded.enabled,
                    quality_flags = excluded.quality_flags
                """,
                (
                    clip.id,
                    clip.dataset_id,
                    clip.audio_path,
                    clip.duration_sec,
                    clip.sample_rate,
                    clip.text,
                    clip.language,
                    clip.emotion,
                    clip.speaker,
                    1 if clip.enabled else 0,
                    json.dumps(clip.quality_flags),
                ),
            )
        return clip

    def _row_to_clip(self, row: sqlite3.Row) -> ClipRecord:
        return ClipRecord(
            id=row["id"],
            dataset_id=row["dataset_id"],
            audio_path=row["audio_path"],
            duration_sec=row["duration_sec"],
            sample_rate=row["sample_rate"],
            text=row["text"],
            language=row["language"],
            emotion=row["emotion"],
            speaker=row["speaker"],
            enabled=bool(row["enabled"]),
            quality_flags=json.loads(row["quality_flags"]),
        )

    def list_clips(self, dataset_id: str) -> list[ClipRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM clips WHERE dataset_id = ? ORDER BY id ASC",
                (dataset_id,),
            ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def get_clip(self, dataset_id: str, clip_id: str) -> ClipRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM clips WHERE dataset_id = ? AND id = ?",
                (dataset_id, clip_id),
            ).fetchone()
        return self._row_to_clip(row) if row else None

    def update_clip(self, dataset_id: str, clip_id: str, patch: dict[str, Any]) -> ClipRecord | None:
        existing = self.get_clip(dataset_id, clip_id)
        if not existing:
            return None
        allowed = {"text", "language", "emotion", "speaker", "enabled"}
        merged = existing.model_dump()
        for k, v in patch.items():
            if k in allowed and v is not None:
                merged[k] = v
        updated = ClipRecord.model_validate(merged)
        return self.upsert_clip(updated)

    def replace_clips(self, dataset_id: str, clips: list[ClipRecord]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM clips WHERE dataset_id = ?", (dataset_id,))
            for clip in clips:
                conn.execute(
                    """
                    INSERT INTO clips (id, dataset_id, audio_path, duration_sec, sample_rate, text, language, emotion, speaker, enabled, quality_flags)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip.id,
                        clip.dataset_id,
                        clip.audio_path,
                        clip.duration_sec,
                        clip.sample_rate,
                        clip.text,
                        clip.language,
                        clip.emotion,
                        clip.speaker,
                        1 if clip.enabled else 0,
                        json.dumps(clip.quality_flags),
                    ),
                )

    def create_job(
        self,
        job_type: str,
        lane: str,
        model_id: str | None = None,
        dataset_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> JobRecord:
        jid = _new_id("job")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, job_type, lane, status, model_id, dataset_id, payload, progress, error_message, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', ?, ?, ?, 0.0, NULL, ?, ?)
                """,
                (jid, job_type, lane, model_id, dataset_id, json.dumps(payload or {}), now, now),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            job_type=row["job_type"],
            lane=row["lane"],
            status=row["status"],
            model_id=row["model_id"],
            dataset_id=row["dataset_id"],
            payload=json.loads(row["payload"]),
            progress=row["progress"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def update_job(self, job_id: str, **fields: Any) -> JobRecord | None:
        allowed = {"status", "progress", "error_message", "payload"}
        sets = ["updated_at = ?"]
        vals: list[Any] = [_utc_now()]
        for k, v in fields.items():
            if k in allowed:
                sets.append(f"{k} = ?")
                vals.append(json.dumps(v) if k == "payload" else v)
        vals.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100").fetchall()
        return [self._row_to_job(r) for r in rows]

    def create_checkpoint(
        self,
        job_id: str,
        model_id: str,
        name: str,
        path: str,
        step: int = 0,
        languages: list[str] | None = None,
        license: str = "Unknown",
        speakers: list[str] | None = None,
    ) -> CheckpointRecord:
        cid = _new_id("ckpt")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (id, job_id, model_id, name, path, step, languages, speakers, license, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    job_id,
                    model_id,
                    name,
                    path,
                    step,
                    json.dumps(languages or []),
                    json.dumps(speakers or []),
                    license,
                    now,
                ),
            )
        return self.get_checkpoint(cid)  # type: ignore[return-value]

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            id=row["id"],
            job_id=row["job_id"],
            model_id=row["model_id"],
            name=row["name"],
            path=row["path"],
            step=row["step"],
            languages=json.loads(row["languages"]),
            speakers=json.loads(row["speakers"]),
            license=row["license"],
            created_at=row["created_at"],
        )

    def list_checkpoints(self) -> list[CheckpointRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM checkpoints ORDER BY created_at DESC").fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def create_sample(
        self,
        model_id: str,
        checkpoint_id: str | None,
        text: str,
        language: str,
        speaker_id: str | None,
        audio_path: str,
        latency_ms: int = 0,
    ) -> SampleRecord:
        sid = _new_id("smp")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO samples (id, model_id, checkpoint_id, text, language, speaker_id, audio_path, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, model_id, checkpoint_id, text, language, speaker_id, audio_path, latency_ms, now),
            )
        return self.get_sample(sid)  # type: ignore[return-value]

    def get_sample(self, sample_id: str) -> SampleRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM samples WHERE id = ?", (sample_id,)).fetchone()
        if not row:
            return None
        return SampleRecord(**dict(row))

    def create_custom_model(self, config: dict[str, Any]) -> dict[str, Any]:
        mid = config["id"]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO custom_models (id, config_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET config_json = excluded.config_json
                """,
                (mid, json.dumps(config), now),
            )
        return {**config, "created_at": now}

    def list_custom_models(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT config_json, created_at FROM custom_models ORDER BY created_at DESC").fetchall()
        return [{**json.loads(r["config_json"]), "created_at": r["created_at"]} for r in rows]

    def delete_custom_model(self, model_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM custom_models WHERE id = ?", (model_id,))
            return cur.rowcount > 0
