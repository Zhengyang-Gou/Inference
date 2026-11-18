"""Source identity snapshot.

A git HEAD hash is not a sufficient identity: the working tree carries the
flowSim integration and every file this project adds.  The manifest therefore
records HEAD, the working-tree status, submodule commits, and a SHA-256 for
every project-owned file that participates in the run.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "git_head",
    "git_status_short",
    "submodule_status",
    "hash_file",
    "hash_files",
    "build_source_manifest",
]


def _git(repo: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def git_head(repo: str | Path) -> str:
    return _git(Path(repo), "rev-parse", "HEAD")


def git_status_short(repo: str | Path) -> list[str]:
    output = _git(Path(repo), "status", "--porcelain")
    return [line for line in output.splitlines() if line.strip()]


def _parse_submodule_line(line: str) -> dict:
    raw = line.rstrip()
    prefix = raw[0] if raw and raw[0] in "+- U" else " "
    body = raw[1:].strip() if prefix != " " else raw.strip()
    commit, _, rest = body.partition(" ")
    path, _, describe = rest.partition(" ")
    return {
        "raw": line,
        "initialized": prefix != "-",
        "modified": prefix == "+",
        "commit": commit,
        "path": path,
        "describe": describe.strip("()"),
    }


def submodule_status(repo: str | Path) -> list[dict]:
    output = _git(Path(repo), "submodule", "status")
    return [_parse_submodule_line(line) for line in output.splitlines() if line.strip()]


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(root: str | Path, paths: Iterable[str | Path]) -> dict[str, str]:
    root_path = Path(root)
    out: dict[str, str] = {}
    for relative in paths:
        candidate = Path(relative)
        absolute = candidate if candidate.is_absolute() else root_path / candidate
        if not absolute.is_file():
            out[str(relative)] = "MISSING"
            continue
        try:
            key = str(absolute.relative_to(root_path))
        except ValueError:
            key = str(absolute)
        out[key] = hash_file(absolute)
    return dict(sorted(out.items()))


def build_source_manifest(
    *,
    repo: str | Path,
    source_paths: Sequence[str | Path],
    build_options: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> dict:
    repo_path = Path(repo)
    return {
        "repo": str(repo_path),
        "git_head": git_head(repo_path),
        "git_status_porcelain": git_status_short(repo_path),
        "submodules": submodule_status(repo_path),
        "source_hashes": hash_files(repo_path, source_paths),
        "build": dict(build_options or {}),
        "notes": list(notes),
    }
