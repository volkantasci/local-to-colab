#!/usr/bin/env python3
"""Workspace registry for independent per-workdir Podman worker containers.

Each registered workspace gets its own container name and a single bind mount
(`<path> -> /workspace`). The shared Colab inference endpoint is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
DEFAULT_CONTAINER_PREFIX = "qwen4-claude-worker"


def registry_path() -> Path:
    override = os.environ.get("QWEN4_WORKSPACES_FILE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".config" / "qwen4-worker" / "workspaces.json"


def load(path: Path | None = None) -> dict[str, Any]:
    target = path or registry_path()
    if not target.exists():
        return {"version": 1, "workspaces": {}}
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("workspaces"), dict):
        raise ValueError(f"Invalid workspace registry: {target}")
    return data


def save(data: dict[str, Any], path: Path | None = None) -> None:
    target = path or registry_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)


def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name.strip()).strip("-").lower()
    return slug or "workspace"


def default_container_name(slug: str) -> str:
    return f"{DEFAULT_CONTAINER_PREFIX}-{slug}"


def add(
    name: str,
    path: str | Path,
    *,
    container: str = "",
    registry: Path | None = None,
) -> dict[str, str]:
    clean_name = name.strip()
    if not NAME_RE.match(clean_name):
        raise ValueError("Workspace name must match [A-Za-z0-9][A-Za-z0-9_-]{0,39}.")
    target = Path(path).expanduser().resolve()
    if not target.is_dir():
        raise ValueError(f"Workspace path is not a directory: {target}")

    data = load(registry)
    entries: dict[str, dict[str, str]] = data["workspaces"]
    existing = entries.get(clean_name, {})
    slug = slugify(clean_name)
    container_name = container.strip() or existing.get("container") or default_container_name(slug)
    for other_name, other in entries.items():
        if other_name != clean_name and other.get("container") == container_name:
            raise ValueError(
                f"Container name '{container_name}' is already used by workspace '{other_name}'."
            )
    entry = {"path": str(target), "container": container_name}
    entries[clean_name] = entry
    save(data, registry)
    return {"name": clean_name, **entry}


def resolve(name: str, *, registry: Path | None = None) -> dict[str, str]:
    clean_name = name.strip()
    data = load(registry)
    entry = data["workspaces"].get(clean_name)
    if not entry:
        raise KeyError(f"Unknown workspace '{clean_name}'. Add it with: qwen4-worker workspace add {clean_name} /path/to/project")
    path = Path(str(entry["path"])).expanduser().resolve()
    if not path.is_dir():
        raise KeyError(f"Workspace '{clean_name}' path is missing: {path}")
    container = str(entry.get("container") or default_container_name(slugify(clean_name)))
    return {"name": clean_name, "path": str(path), "container": container}


def remove(name: str, *, registry: Path | None = None) -> dict[str, str] | None:
    clean_name = name.strip()
    data = load(registry)
    entry = data["workspaces"].pop(clean_name, None)
    if entry is None:
        return None
    save(data, registry)
    return {"name": clean_name, **entry}


def _git_root(path: Path) -> Path:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            text=True,
            capture_output=True,
        )
    except OSError:
        return path
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return path


def _git_branch(root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            capture_output=True,
        )
    except OSError:
        return ""
    branch = proc.stdout.strip()
    return "" if branch in ("", "HEAD") else branch


def ensure_for_path(
    path: str | Path = ".",
    *,
    registry: Path | None = None,
    persist: bool = True,
) -> dict[str, str]:
    """Reuse a registered workspace for this path, or auto-create one.

    The git worktree root is preferred over a nested subdirectory. The generated name is
    stable (`auto-<branch-or-dir>-<path-hash>`), so repeated dispatches reuse the same
    container instead of creating a new one.
    """
    target = Path(path).expanduser()
    if target.is_file():
        target = target.parent
    target = target.resolve()
    root = _git_root(target)
    if root in (Path("/"), Path.home()):
        raise ValueError(f"Refusing to auto-register unsafe workspace path: {root}")

    data = load(registry)
    for name, entry in data["workspaces"].items():
        try:
            if Path(entry.get("path", "")).expanduser().resolve() == root:
                return {
                    "name": name,
                    "path": str(root),
                    "container": str(entry.get("container") or default_container_name(slugify(name))),
                }
        except OSError:
            continue

    branch = _git_branch(root)
    label = branch or root.name or "workspace"
    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:6]
    name = f"auto-{slugify(label)[:24]}-{digest}"
    entry = {"path": str(root), "container": default_container_name(slugify(name))}
    if persist:
        data["workspaces"][name] = entry
        save(data, registry)
    return {"name": name, **entry}


def list_entries(*, registry: Path | None = None) -> list[dict[str, str]]:
    data = load(registry)
    rows: list[dict[str, str]] = []
    for name, entry in sorted(data["workspaces"].items()):
        rows.append(
            {
                "name": name,
                "path": str(entry.get("path", "")),
                "container": str(entry.get("container") or default_container_name(slugify(name))),
            }
        )
    return rows
