"""Automatische Erstinstallation: liest requirements.txt im Workspace-Root
und installiert fehlende Pakete nach. Merkt sich per Hash in
.deps_installed.json, dass alles passt, damit der nächste Start schnell bleibt."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as im
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
MARKER = WORKSPACE / ".deps_installed.json"
REQUIREMENTS = WORKSPACE / "requirements.txt"


def _hash_file(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _package_name(line: str) -> str | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    for sep in ("==", ">=", "<=", "~=", "!=", ">", "<", ";"):
        if sep in line:
            line = line.split(sep)[0]
            break
    return line.strip() or None


def _is_installed(pkg_name: str) -> bool:
    try:
        im.distribution(pkg_name)
        return True
    except im.PackageNotFoundError:
        return False


def ensure_dependencies(progress=None) -> list[Path]:
    if not REQUIREMENTS.exists():
        return []
    digest = _hash_file(REQUIREMENTS)
    if MARKER.exists() and MARKER.read_text(encoding="utf-8").strip() == digest:
        return []

    pkg_lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    missing = [n for n in (_package_name(l) for l in pkg_lines) if n and not _is_installed(n)]
    touched: list[Path] = []
    if missing:
        if progress:
            progress(REQUIREMENTS, missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)], check=False)
        touched.append(REQUIREMENTS)

    importlib.invalidate_caches()
    MARKER.write_text(digest, encoding="utf-8")
    return touched
