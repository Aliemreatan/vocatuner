"""Tests for 4-source dataset ingestion, HF streaming caps, SSRF, and zip-slip guards."""

import io
import tarfile
import zipfile

import httpx
import numpy as np
import pytest

from vocatuner.datasets.ingest_hf import (
    HF_PRESETS,
    import_hf_dataset,
    inspect_hf_dataset,
)
from vocatuner.datasets.ingest_upload import import_ready_archive, save_raw_audio
from vocatuner.datasets.ingest_url import (
    import_from_url,
    safe_extract_tar,
    safe_extract_zip,
    validate_public_url,
)
from vocatuner.datasets.schemas import HFImportRequest, HFInspectRequest, URLImportRequest


def test_hf_presets_include_turkish_and_english():
    ids = {p["repo_id"] for p in HF_PRESETS}
    assert {
        "atasoglu/turkish-emotional-speech-11h",
        "serdarcaglar/turkish-tts-audiobooks",
        "MrDragonFox/Elise",
        "keithito/lj_speech",
    } <= ids


def test_hf_streaming_respects_max_clips_and_skips_bad_rows(tmp_path):
    sr = 24000
    good_arr = np.zeros(sr * 2, dtype=np.float32)

    def fake_loader(*args, streaming=False, **kwargs):
        assert streaming is True
        yield {"audio": None, "text": "bad row"}
        yield {"audio": {"array": good_arr, "sampling_rate": sr}, "text": ""}
        for i in range(500):
            yield {
                "audio": {"array": good_arr, "sampling_rate": sr},
                "text": f"line {i}",
                "speaker": "spk1" if i % 2 == 0 else "spk2",
                "language": "tr",
            }

    clips = import_hf_dataset(
        tmp_path,
        "d1",
        HFImportRequest(
            repo_id="org/ds",
            max_clips=3,
            max_minutes=15,
            speaker_col="speaker",
            speaker_value="spk1",
            lang_col="language",
        ),
        loader=fake_loader,
    )
    assert len(clips) == 3
    assert all(c.speaker == "spk1" and c.language == "tr" for c in clips)


def test_hf_streaming_respects_max_minutes_cap(tmp_path):
    sr = 16000
    ten_sec = np.zeros(sr * 10, dtype=np.float32)

    def fake_loader(*args, streaming=False, **kwargs):
        assert streaming is True
        for i in range(200):
            yield {"audio": {"array": ten_sec, "sampling_rate": sr}, "text": f"ut {i}"}

    clips = import_hf_dataset(
        tmp_path,
        "d1",
        HFImportRequest(repo_id="org/ds", max_clips=100, max_minutes=0.4),
        loader=fake_loader,
    )
    # 0.4 min = 24 sec -> at most 3 clips of 10s (stops once reached >= 24s)
    assert 2 <= len(clips) <= 3


def test_hf_inspect_autodetects_columns():
    def fake_loader(*args, streaming=False, **kwargs):
        assert streaming is True
        yield {"audio": {"array": [], "sampling_rate": 16000}, "transcription": "hi", "speaker_id": "a", "lang": "en"}

    info = inspect_hf_dataset(HFInspectRequest(repo_id="org/ds"), loader=fake_loader)
    assert info["suggested_columns"]["audio_col"] == "audio"
    assert info["suggested_columns"]["text_col"] == "transcription"
    assert info["suggested_columns"]["speaker_col"] == "speaker_id"
    assert info["suggested_columns"]["lang_col"] == "lang"


def test_url_blocks_ssrf_and_non_http_schemes():
    for bad in ("http://127.0.0.1/a.wav", "http://169.254.169.254/latest/meta-data", "file:///etc/passwd", "http://10.0.0.1/x.wav"):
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

    # Symlink entry inside zip
    sym_buf = io.BytesIO()
    with zipfile.ZipFile(sym_buf, "w") as zf:
        zi = zipfile.ZipInfo("evil_link")
        zi.create_system = 3
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    szp = tmp_path / "sym.zip"
    szp.write_bytes(sym_buf.getvalue())
    with pytest.raises(ValueError, match="symlink"):
        safe_extract_zip(szp, tmp_path / "out_sym")

    # Symlink entry inside tar
    tpath = tmp_path / "sym.tar.gz"
    with tarfile.open(tpath, "w:gz") as tf:
        ti = tarfile.TarInfo("evil_tar_link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="symlink"):
        safe_extract_tar(tpath, tmp_path / "out_tar")


def test_import_from_url_checks_magic_bytes_and_saves_wav(tmp_path, tiny_wav_bytes):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sample.wav":
            return httpx.Response(200, headers={"content-type": "audio/wav"}, content=tiny_wav_bytes)
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>nope</html>")

    transport = httpx.MockTransport(handler)
    paths = import_from_url(
        tmp_path,
        "d1",
        URLImportRequest(url="https://example.com/sample.wav"),
        allow_private=True,
        transport=transport,
    )
    assert len(paths) == 1 and paths[0].exists()
    with pytest.raises(ValueError, match="Unsupported|magic"):
        import_from_url(
            tmp_path,
            "d1",
            URLImportRequest(url="https://example.com/bad.wav"),
            allow_private=True,
            transport=transport,
        )


def test_save_raw_audio_sanitizes_path_traversal(tmp_path, tiny_wav_bytes):
    p = save_raw_audio(tmp_path, "../../evil.wav", tiny_wav_bytes)
    assert p.parent == tmp_path / "raw"
    assert p.name == "evil.wav"


def test_ready_ljspeech_zip_import(tmp_path, tiny_wav_bytes):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("metadata.csv", "001|Merhaba dünya|Merhaba dünya\n")
        zf.writestr("wavs/001.wav", tiny_wav_bytes)
    clips = import_ready_archive(tmp_path, buf.getvalue(), default_language="tr", default_speaker="user")
    assert len(clips) == 1
    assert clips[0].text == "Merhaba dünya"
    assert clips[0].language == "tr"


def test_metadata_csv_path_traversal_blocked(tmp_path, tiny_wav_bytes):
    secret = tmp_path / "secret.wav"
    secret.write_bytes(tiny_wav_bytes)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("metadata.csv", f"{secret.resolve()}|secret|secret\n")
    clips = import_ready_archive(tmp_path / "ds", buf.getvalue(), default_language="tr", default_speaker="user")
    assert clips == []
    clips_dir = tmp_path / "ds" / "clips"
    assert not any(clips_dir.iterdir()) if clips_dir.exists() else True


def test_url_blocks_cgnat_and_ipv4_mapped_ssrf():
    for bad in ("http://100.64.0.1/a.wav", "http://100.100.100.200/latest", "http://[::ffff:127.0.0.1]/a.wav"):
        with pytest.raises(ValueError, match="non-public"):
            validate_public_url(bad, allow_private=False)


def test_safe_extract_zip_leaves_no_partial_files_on_failure(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("good.txt", "hello")
        zf.writestr("../escape.txt", "evil")
    zp = tmp_path / "mixed.zip"
    zp.write_bytes(buf.getvalue())
    out = tmp_path / "extract_out"
    with pytest.raises(ValueError):
        safe_extract_zip(zp, out)
    assert not (out / "good.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_hf_streaming_stops_at_max_scanned_rows(tmp_path):
    sr = 16000
    arr = np.zeros(sr * 2, dtype=np.float32)
    scanned = 0

    def fake_loader(*args, streaming=False, **kwargs):
        nonlocal scanned
        for i in range(10000):
            scanned += 1
            yield {"audio": {"array": arr, "sampling_rate": sr}, "text": f"row {i}", "speaker": "other"}

    clips = import_hf_dataset(
        tmp_path,
        "d1",
        HFImportRequest(repo_id="org/ds", max_clips=5, speaker_col="speaker", speaker_value="missing"),
        loader=fake_loader,
        max_scanned_rows=50,
    )
    assert clips == []
    assert scanned <= 51

