"""Manifest artefak model dengan checksum SHA-256 untuk memeriksa integritas berkas."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from panji_event import __version__
from panji_event.utils import sha256_file

MANIFEST = "manifest.json"
SCHEMA_VERSION = 1


class ArtifactIntegrityError(RuntimeError):
    """Berkas artefak hilang atau checksum tidak cocok."""


def write_manifest(directory: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    d = Path(directory)
    files = {
        p.relative_to(d).as_posix(): sha256_file(p)
        for p in sorted(d.rglob("*"))
        if p.is_file() and p.name != MANIFEST
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload,
        "files": files,
    }
    (d / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def read_and_verify_manifest(directory: str | Path) -> dict[str, Any]:
    """Baca manifest dan pastikan seluruh berkas yang tercatat ada dan checksum-nya cocok.

    Catatan: ini melindungi dari berkas rusak/tidak lengkap. Ini BUKAN jaminan keamanan terhadap
    artefak berbahaya (joblib memakai pickle); muat artefak hanya dari sumber tepercaya.
    """
    d = Path(directory)
    mf = d / MANIFEST
    if not mf.is_file():
        raise ArtifactIntegrityError(f"{mf} tidak ditemukan; direktori ini bukan artefak model yang valid")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            f"schema_version {manifest.get('schema_version')} tidak didukung (diharapkan {SCHEMA_VERSION})"
        )
    for rel, expected in manifest.get("files", {}).items():
        p = d / rel
        if not p.is_file():
            raise ArtifactIntegrityError(f"berkas artefak hilang: {rel}")
        if sha256_file(p) != expected:
            raise ArtifactIntegrityError(f"checksum tidak cocok: {rel}")
    return manifest
