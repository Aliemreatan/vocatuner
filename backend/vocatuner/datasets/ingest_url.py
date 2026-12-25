"""SSRF-safe direct audio URL and archive (.zip / .tar.gz) ingestion with zip-slip/symlink/bomb protection."""

from __future__ import annotations

import ipaddress
import re
import socket
import tarfile
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Callable

import httpx

from vocatuner.datasets.schemas import ALLOWED_ARCHIVE_EXTS, ALLOWED_AUDIO_EXTS, URLImportRequest

MAX_ARCHIVE_FILES = 5000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB

__all__ = [
    "ALLOWED_AUDIO_EXTS",
    "ALLOWED_ARCHIVE_EXTS",
    "sanitize_filename",
    "validate_public_url",
    "safe_extract_zip",
    "safe_extract_tar",
    "detect_magic_type",
    "import_from_url",
]


def sanitize_filename(filename: str) -> str:
    """Strip directory components and dangerous characters from an uploaded filename."""
    base = Path(filename.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return base or "audio.wav"


def validate_public_url(url: str, allow_private: bool = False) -> None:
    """Allow only http(s) URLs and block non-global targets unless opted out."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}. Only http and https are allowed.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must contain a valid hostname.")
    if allow_private:
        return

    try:
        ip = ipaddress.ip_address(host)
        _assert_public_ip(ip)
        return
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {host}") from exc

    if not infos:
        raise ValueError(f"Hostname resolved to no addresses: {host}")
    for info in infos:
        addr_str = info[4][0]
        _assert_public_ip(ipaddress.ip_address(addr_str))


def _assert_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if not ip.is_global:
        raise ValueError(f"Blocked non-public target IP: {ip}")


def _is_within(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    """Validate all ZIP entries (no symlinks/traversal/bombs) before extracting any file."""
    target_dir = Path(target_dir)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_FILES:
            raise ValueError(f"Archive contains too many entries ({len(infos)} > {MAX_ARCHIVE_FILES}).")

        total_bytes = 0
        validated: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Refusing to extract symlink from zip archive: {info.filename}")
            raw_name = info.filename.replace("\\", "/")
            member_path = Path(raw_name)
            if member_path.is_absolute() or ".." in member_path.parts or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Blocked path traversal entry in zip archive: {info.filename}")
            dest = (target_dir / member_path).resolve()
            if not _is_within(target_dir, dest):
                raise ValueError(f"Blocked zip-slip entry: {info.filename}")
            total_bytes += max(0, int(info.file_size))
            if total_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ValueError("Archive uncompressed size exceeds safety limit.")
            validated.append((info, dest))

        target_dir.mkdir(parents=True, exist_ok=True)
        written_bytes = 0
        for info, dest in validated:
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                while chunk := src.read(65536):
                    written_bytes += len(chunk)
                    if written_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                        raise ValueError("Archive expanded beyond safety limit.")
                    dst.write(chunk)
            extracted.append(dest)
    return extracted


def safe_extract_tar(tar_path: Path, target_dir: Path) -> list[Path]:
    """Validate all TAR/TAR.GZ entries (no symlinks/hardlinks/traversal/bombs) before extracting."""
    target_dir = Path(target_dir)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        if len(members) > MAX_ARCHIVE_FILES:
            raise ValueError(f"Archive contains too many entries ({len(members)} > {MAX_ARCHIVE_FILES}).")

        total_bytes = 0
        validated: list[tuple[tarfile.TarInfo, Path]] = []
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing to extract symlink or hardlink from tar archive: {member.name}")
            raw_name = member.name.replace("\\", "/")
            member_path = Path(raw_name)
            if member_path.is_absolute() or ".." in member_path.parts or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Blocked path traversal entry in tar archive: {member.name}")
            dest = (target_dir / member_path).resolve()
            if not _is_within(target_dir, dest):
                raise ValueError(f"Blocked tar-slip entry: {member.name}")
            total_bytes += max(0, int(member.size))
            if total_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ValueError("Archive uncompressed size exceeds safety limit.")
            validated.append((member, dest))

        target_dir.mkdir(parents=True, exist_ok=True)
        for member, dest in validated:
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src, dest.open("wb") as dst:
                while chunk := src.read(65536):
                    dst.write(chunk)
            extracted.append(dest)
    return extracted


def detect_magic_type(header: bytes) -> str | None:
    """Identify supported audio or archive formats via leading magic bytes."""
    if header.startswith(b"RIFF") and b"WAVE" in header[:16]:
        return ".wav"
    if header.startswith(b"fLaC"):
        return ".flac"
    if header.startswith(b"OggS"):
        return ".ogg"
    if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return ".mp3"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return ".m4a"
    if header.startswith(b"PK\x03\x04"):
        return ".zip"
    if header.startswith(b"\x1f\x8b"):
        return ".tar.gz"
    return None


def import_from_url(
    dataset_dir: Path,
    dataset_id: str,
    req: URLImportRequest,
    allow_private: bool = False,
    max_bytes: int = 500 * 1024 * 1024,
    transport: httpx.BaseTransport | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_flag: Path | None = None,
) -> list[Path]:
    """Download a public direct audio file or archive into dataset_dir/raw safely."""
    validate_public_url(req.url, allow_private=allow_private)
    raw_dir = Path(dataset_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    run_tag = uuid.uuid4().hex[:8]
    url_name = sanitize_filename(urllib.parse.urlparse(req.url).path or "download.bin")
    tmp_file = raw_dir / f".download_{run_tag}_{url_name}"
    total = 0
    header = b""

    with httpx.Client(timeout=60.0, follow_redirects=False, transport=transport) as client:
        with client.stream("GET", req.url) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "")
                next_url = urllib.parse.urljoin(req.url, loc)
                validate_public_url(next_url, allow_private=allow_private)
                raise ValueError(f"Redirects are not auto-followed for SSRF safety. Use direct URL: {next_url}")
            resp.raise_for_status()
            with tmp_file.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if cancel_flag is not None and cancel_flag.exists():
                        out.close()
                        tmp_file.unlink(missing_ok=True)
                        raise RuntimeError("URL import cancelled by user.")
                    if len(header) < 32:
                        header += chunk[: 32 - len(header)]
                    total += len(chunk)
                    if total > max_bytes:
                        out.close()
                        tmp_file.unlink(missing_ok=True)
                        raise ValueError(f"Download exceeded max_bytes limit ({max_bytes}).")
                    out.write(chunk)
                    if on_progress:
                        on_progress(min(0.9, total / max(max_bytes, 1)), f"Downloaded {total} bytes")

    detected = detect_magic_type(header)
    if detected is None:
        tmp_file.unlink(missing_ok=True)
        raise ValueError("Unsupported file format or invalid magic bytes for audio/archive download.")

    if detected in (".zip", ".tar.gz"):
        extract_dir = raw_dir / f"url_archive_{dataset_id}_{run_tag}"
        try:
            if detected == ".zip":
                files = safe_extract_zip(tmp_file, extract_dir)
            else:
                files = safe_extract_tar(tmp_file, extract_dir)
        finally:
            tmp_file.unlink(missing_ok=True)
        audio_files = [f for f in files if f.suffix.lower() in ALLOWED_AUDIO_EXTS]
        if on_progress:
            on_progress(1.0, f"Extracted {len(audio_files)} audio files")
        return audio_files

    final_name = url_name if url_name.lower().endswith(detected) else f"{Path(url_name).stem}{detected}"
    final_path = raw_dir / final_name
    if final_path.exists():
        final_path = raw_dir / f"{final_path.stem}_{run_tag}{final_path.suffix}"
    tmp_file.replace(final_path)
    if on_progress:
        on_progress(1.0, f"Saved {final_path.name}")
    return [final_path]
