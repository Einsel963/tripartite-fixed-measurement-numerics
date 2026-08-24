"""Reproducible run directories, manifests, and result serialization.

The numerical verification driver writes every invocation into a fresh
``data/numerical_runs/<run_id>`` directory.  This module owns that directory
and deliberately refuses path traversal and accidental overwrites.  A
validated production run may subsequently *copy* selected artifacts to the
canonical files directly under ``data/``; the raw run is never moved or
deleted.

JSON written here is standards-compliant (``NaN`` and infinities are encoded
explicitly) and preserves NumPy arrays and complex numbers through tagged
objects.  CSV compound cells use the same canonical JSON encoding.
"""

from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


JSON_TAG = "__numerics_type__"
MANIFEST_SCHEMA_VERSION = 1
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PROMOTABLE_SUFFIXES = {".csv", ".json", ".tex"}


def _json_compatible(value: Any) -> Any:
    """Convert supported scientific Python objects to tagged JSON values."""

    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, np.ndarray):
        return {
            JSON_TAG: "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": _json_compatible(value.tolist()),
        }
    if isinstance(value, complex):
        return {
            JSON_TAG: "complex",
            "real": _json_compatible(float(value.real)),
            "imag": _json_compatible(float(value.imag)),
        }
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            encoded = "nan"
        elif value > 0:
            encoded = "+inf"
        else:
            encoded = "-inf"
        return {JSON_TAG: "nonfinite_float", "value": encoded}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return {JSON_TAG: "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {JSON_TAG: "date", "value": value.isoformat()}
    if isinstance(value, bytes):
        return {
            JSON_TAG: "bytes_base64",
            "value": base64.b64encode(value).decode("ascii"),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _json_compatible(asdict(value))
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            string_key = str(key)
            if string_key in converted:
                raise ValueError(f"JSON key collision after string conversion: {key!r}")
            converted[string_key] = _json_compatible(item)
        return converted
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_json_compatible(item) for item in value]
        return sorted(converted, key=_canonical_json_text)
    raise TypeError(f"Unsupported JSON value of type {type(value).__name__}")


def numpy_object_hook(value: dict[str, Any]) -> Any:
    """Decode tagged values produced by :func:`_json_compatible`."""

    kind = value.get(JSON_TAG)
    if kind == "complex":
        return complex(value["real"], value["imag"])
    if kind == "nonfinite_float":
        mapping = {"nan": math.nan, "+inf": math.inf, "-inf": -math.inf}
        return mapping[value["value"]]
    if kind == "ndarray":
        array = np.asarray(value["data"], dtype=np.dtype(value["dtype"]))
        return array.reshape(tuple(value["shape"]))
    if kind == "datetime":
        return datetime.fromisoformat(value["value"])
    if kind == "date":
        return date.fromisoformat(value["value"])
    if kind == "bytes_base64":
        return base64.b64decode(value["value"].encode("ascii"))
    return value


def _canonical_json_text(value: Any) -> str:
    return json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def hash_json(value: Any) -> str:
    """Return a SHA-256 digest of the canonical tagged JSON representation."""

    return hashlib.sha256(_canonical_json_text(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a regular file without loading it wholly into memory."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Cannot hash missing regular file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_child(root: Path, relative: str | Path) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Path must be relative and remain within {root}: {relative}")
    root_resolved = root.resolve(strict=False)
    target = (root_resolved / relative_path).resolve(strict=False)
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes managed root {root}: {relative}") from exc
    return target


def _atomic_text_write(
    target: Path,
    text: str,
    *,
    allowed_root: Path,
    overwrite: bool = False,
) -> None:
    target = _safe_child(allowed_root, target.relative_to(allowed_root))
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {target}")
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing artifact: {target}")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def atomic_write_text(
    target: str | Path,
    text: str,
    *,
    allowed_root: str | Path,
    overwrite: bool = False,
) -> None:
    """Atomically write UTF-8 text, restricted to an explicitly owned root."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    root = Path(allowed_root).resolve(strict=False)
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = _safe_child(root, target_path)
    else:
        try:
            target_path.resolve(strict=False).relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Text target is outside allowed root {root}") from exc
        target_path = target_path.resolve(strict=False)
    _atomic_text_write(target_path, text, allowed_root=root, overwrite=overwrite)


def atomic_write_json(
    target: str | Path,
    value: Any,
    *,
    allowed_root: str | Path,
    overwrite: bool = False,
) -> None:
    """Atomically write tagged JSON, restricted to an explicitly owned root."""

    root = Path(allowed_root).resolve(strict=False)
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = _safe_child(root, target_path)
    else:
        try:
            target_path.resolve(strict=False).relative_to(root)
        except ValueError as exc:
            raise ValueError(f"JSON target is outside allowed root {root}") from exc
        target_path = target_path.resolve(strict=False)
    body = json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    _atomic_text_write(target_path, body, allowed_root=root, overwrite=overwrite)


def _csv_cell(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return format(value, ".17g")
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    return _canonical_json_text(value)


def atomic_write_csv(
    target: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    allowed_root: str | Path,
    fieldnames: Sequence[str] | None = None,
    overwrite: bool = False,
) -> None:
    """Atomically write mapping rows as UTF-8 CSV within an owned root."""

    materialized = list(rows)
    if fieldnames is None:
        inferred: list[str] = []
        seen: set[str] = set()
        for row in materialized:
            for key in row:
                string_key = str(key)
                if string_key not in seen:
                    seen.add(string_key)
                    inferred.append(string_key)
        if not inferred:
            raise ValueError("fieldnames are required when writing an empty CSV")
        fieldnames = inferred
    names = [str(name) for name in fieldnames]
    if len(names) != len(set(names)):
        raise ValueError("CSV fieldnames must be unique")

    root = Path(allowed_root).resolve(strict=False)
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = _safe_child(root, target_path)
    else:
        try:
            target_path.resolve(strict=False).relative_to(root)
        except ValueError as exc:
            raise ValueError(f"CSV target is outside allowed root {root}") from exc
        target_path = target_path.resolve(strict=False)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {target_path}")

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            dir=target_path.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(
                handle,
                fieldnames=names,
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in materialized:
                normalized = {str(key): _csv_cell(item) for key, item in row.items()}
                writer.writerow(normalized)
            handle.flush()
            os.fsync(handle.fileno())
        if target_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing artifact: {target_path}")
        os.replace(temporary_name, target_path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _run_git(arguments: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=5,
    )


def capture_git_state(cwd: str | Path = ".") -> dict[str, Any]:
    """Describe Git provenance, reporting ``git_available=false`` off-worktree."""

    directory = Path(cwd).resolve(strict=False)
    try:
        version_result = subprocess.run(
            ["git", "--version"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {
            "git_available": False,
            "git_executable_available": False,
            "reason": type(exc).__name__,
        }
    executable_available = version_result.returncode == 0
    try:
        inside = _run_git(["rev-parse", "--is-inside-work-tree"], directory)
    except subprocess.TimeoutExpired:
        return {
            "git_available": False,
            "git_executable_available": executable_available,
            "git_version": version_result.stdout.strip() or None,
            "reason": "git_rev_parse_timeout",
        }
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        diagnostic = (inside.stderr or inside.stdout).strip().replace("\n", " ")
        return {
            "git_available": False,
            "git_executable_available": executable_available,
            "git_version": version_result.stdout.strip() or None,
            "reason": "not_a_git_worktree",
            "diagnostic": diagnostic[:500] or None,
        }

    root = _run_git(["rev-parse", "--show-toplevel"], directory)
    commit = _run_git(["rev-parse", "HEAD"], directory)
    status = _run_git(["status", "--porcelain=v1", "--untracked-files=normal"], directory)
    status_lines = [line for line in status.stdout.splitlines() if line.strip()]
    return {
        "git_available": True,
        "git_executable_available": executable_available,
        "git_version": version_result.stdout.strip() or None,
        "worktree_root": root.stdout.strip() or None,
        "commit": commit.stdout.strip() or None,
        "dirty": bool(status_lines),
        "status_entry_count": len(status_lines),
    }


_SOLVER_DISTRIBUTIONS = {
    "CLARABEL": "clarabel",
    "COPT": "coptpy",
    "CPLEX": "cplex",
    "CVXOPT": "cvxopt",
    "ECOS": "ecos",
    "ECOS_BB": "ecos",
    "GUROBI": "gurobipy",
    "MOSEK": "Mosek",
    "OSQP": "osqp",
    "SCIP": "pyscipopt",
    "SCIPY": "scipy",
    "SCS": "scs",
    "SDPA": "sdpa-python",
    "XPRESS": "xpress",
}


def _distribution_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_environment() -> dict[str, Any]:
    """Capture interpreter, platform, numerical packages, and SDP solvers."""

    packages: dict[str, str | None] = {
        "numpy": np.__version__,
        "scipy": _distribution_version("scipy"),
        "cvxpy": _distribution_version("cvxpy"),
    }
    installed_solvers: list[str] = []
    cvxpy_error: str | None = None
    try:
        import cvxpy as cp

        installed_solvers = sorted(cp.installed_solvers())
        packages["cvxpy"] = cp.__version__
    except Exception as exc:  # pragma: no cover - diagnostic path
        cvxpy_error = f"{type(exc).__name__}: {exc}"
    solver_versions: dict[str, dict[str, str | None]] = {}
    for solver in installed_solvers:
        distribution = _SOLVER_DISTRIBUTIONS.get(solver, solver.lower())
        solver_versions[solver] = {
            "distribution": distribution,
            "version": _distribution_version(distribution),
        }
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "compiler": platform.python_compiler(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "architecture": platform.architecture()[0],
            "byteorder": sys.byteorder,
        },
        "packages": packages,
        "installed_solvers": installed_solvers,
        "solver_versions": solver_versions,
        "cvxpy_capture_error": cvxpy_error,
    }


def collect_source_hashes(
    sources: Iterable[str | Path] | Mapping[str, str | Path],
    *,
    cwd: str | Path = ".",
) -> dict[str, dict[str, Any]]:
    """Hash source files under stable labels for a run manifest."""

    base = Path(cwd).resolve(strict=False)
    if isinstance(sources, Mapping):
        entries = [(str(label), Path(path)) for label, path in sources.items()]
    else:
        entries = []
        for path_value in sources:
            path = Path(path_value)
            resolved = path if path.is_absolute() else base / path
            resolved = resolved.resolve(strict=False)
            try:
                label = resolved.relative_to(base).as_posix()
            except ValueError:
                label = resolved.as_posix()
            entries.append((label, resolved))
    results: dict[str, dict[str, Any]] = {}
    for label, path in sorted(entries, key=lambda item: item[0]):
        resolved = path if path.is_absolute() else base / path
        resolved = resolved.resolve(strict=False)
        if label in results:
            raise ValueError(f"Duplicate source label: {label}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Source file does not exist: {resolved}")
        try:
            manifest_path = resolved.relative_to(base).as_posix()
        except ValueError:
            manifest_path = resolved.as_posix()
        results[label] = {
            "path": manifest_path,
            "bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }
    return results


def _timestamp_pair() -> tuple[str, str]:
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone()
    return now_utc.isoformat(), now_local.isoformat()


def _normalize_command(command: str | Sequence[str] | None) -> dict[str, Any]:
    if command is None:
        argv = [sys.executable, *sys.argv]
        return {"argv": argv, "display": subprocess.list2cmdline(argv)}
    if isinstance(command, str):
        return {"argv": None, "display": command}
    argv = [str(item) for item in command]
    return {"argv": argv, "display": subprocess.list2cmdline(argv)}


def generate_run_id(mode: str) -> str:
    """Generate a sortable UTC run identifier with collision-resistant suffix."""

    safe_mode = re.sub(r"[^A-Za-z0-9._-]+", "-", mode).strip(".-_") or "run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{stamp}_{safe_mode}_{secrets.token_hex(4)}"


@dataclass
class RunContext:
    """Exclusive owner of one immutable raw numerical run directory."""

    run_id: str
    run_dir: Path
    data_root: Path
    canonical_root: Path
    mode: str
    seed: int
    command: dict[str, Any]
    config: Any
    config_hash: str
    source_hashes: dict[str, dict[str, Any]]
    started_utc: str
    started_local: str
    start_warnings: list[Any] = field(default_factory=list)
    _monotonic_start: float = field(default_factory=time.monotonic, repr=False)
    _finalized: bool = field(default=False, repr=False)

    def path(self, relative: str | Path) -> Path:
        return _safe_child(self.run_dir, relative)

    def write_json(
        self,
        relative: str | Path,
        value: Any,
        *,
        overwrite: bool = False,
    ) -> Path:
        target = self.path(relative)
        atomic_write_json(target, value, allowed_root=self.run_dir, overwrite=overwrite)
        return target

    def write_text(
        self,
        relative: str | Path,
        text: str,
        *,
        overwrite: bool = False,
    ) -> Path:
        target = self.path(relative)
        atomic_write_text(target, text, allowed_root=self.run_dir, overwrite=overwrite)
        return target

    def write_csv(
        self,
        relative: str | Path,
        rows: Iterable[Mapping[str, Any]],
        *,
        fieldnames: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> Path:
        target = self.path(relative)
        atomic_write_csv(
            target,
            rows,
            allowed_root=self.run_dir,
            fieldnames=fieldnames,
            overwrite=overwrite,
        )
        return target

    def finalize(
        self,
        status: str,
        *,
        warnings: Iterable[Any] = (),
        output_files: Iterable[str | Path] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write ``final_manifest.json`` once and return its path."""

        if self._finalized or self.path("final_manifest.json").exists():
            raise FileExistsError("This run already has a final manifest")
        if not status or not isinstance(status, str):
            raise ValueError("A nonempty string status is required")
        if output_files is None:
            candidates = [
                item
                for item in self.run_dir.rglob("*")
                if item.is_file()
                and item.name not in {"start_manifest.json", "final_manifest.json"}
                and not item.name.endswith(".tmp")
            ]
        else:
            candidates = [self.path(item) for item in output_files]
        output_hashes: dict[str, dict[str, Any]] = {}
        for path in sorted(candidates, key=lambda item: item.as_posix()):
            if not path.is_file():
                raise FileNotFoundError(f"Declared output file is missing: {path}")
            label = path.relative_to(self.run_dir).as_posix()
            output_hashes[label] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        ended_utc, ended_local = _timestamp_pair()
        final_warnings = [*self.start_warnings, *list(warnings)]
        manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "manifest_kind": "final",
            "run_id": self.run_id,
            "mode": self.mode,
            "seed": self.seed,
            "status": status,
            "command": self.command,
            "timestamps": {
                "started_utc": self.started_utc,
                "started_local": self.started_local,
                "ended_utc": ended_utc,
                "ended_local": ended_local,
                "elapsed_seconds": time.monotonic() - self._monotonic_start,
            },
            "config_hash_sha256": self.config_hash,
            "config": self.config,
            "source_hashes": self.source_hashes,
            "start_manifest_sha256": sha256_file(self.path("start_manifest.json")),
            "output_hashes": output_hashes,
            "warnings": final_warnings,
        }
        if extra:
            manifest["extra"] = dict(extra)
        target = self.write_json("final_manifest.json", manifest)
        self._finalized = True
        return target


def create_run(
    *,
    data_root: str | Path,
    canonical_root: str | Path | None = None,
    mode: str,
    seed: int,
    config: Any,
    source_files: Iterable[str | Path] | Mapping[str, str | Path],
    command: str | Sequence[str] | None = None,
    cwd: str | Path = ".",
    run_id: str | None = None,
    warnings: Iterable[Any] = (),
) -> RunContext:
    """Create a fresh run directory and atomically write its start manifest."""

    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    mode_text = str(mode)
    if mode_text not in {"pilot", "production", "selftest"}:
        raise ValueError("mode must be 'pilot', 'production', or 'selftest'")
    identifier = run_id or generate_run_id(mode_text)
    if not RUN_ID_PATTERN.fullmatch(identifier):
        raise ValueError(f"Unsafe run_id: {identifier!r}")

    root = Path(data_root).resolve(strict=False)
    canonical = (
        Path(canonical_root).resolve(strict=False)
        if canonical_root is not None
        else root
    )
    working_directory = Path(cwd).resolve(strict=False)
    source_hashes = collect_source_hashes(source_files, cwd=working_directory)
    config_hash = hash_json(config)
    command_record = _normalize_command(command)
    environment = capture_environment()
    git_state = capture_git_state(working_directory)
    started_utc, started_local = _timestamp_pair()
    warning_list = list(warnings)

    runs_root = root / "numerical_runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / identifier
    run_dir.mkdir(parents=False, exist_ok=False)
    context = RunContext(
        run_id=identifier,
        run_dir=run_dir,
        data_root=root,
        canonical_root=canonical,
        mode=mode_text,
        seed=int(seed),
        command=command_record,
        config=config,
        config_hash=config_hash,
        source_hashes=source_hashes,
        started_utc=started_utc,
        started_local=started_local,
        start_warnings=warning_list,
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_kind": "start",
        "run_id": identifier,
        "mode": mode_text,
        "seed": int(seed),
        "status": "started",
        "command": command_record,
        "timestamps": {
            "started_utc": started_utc,
            "started_local": started_local,
        },
        "config_hash_sha256": config_hash,
        "config": config,
        "source_hashes": source_hashes,
        "environment": environment,
        "git": git_state,
        "warnings": warning_list,
    }
    context.write_json("start_manifest.json", manifest)
    return context


def _atomic_copy(source: Path, target: Path, *, overwrite: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite canonical artifact: {target}")
    temporary_name: str | None = None
    try:
        with source.open("rb") as input_handle, tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as output_handle:
            temporary_name = output_handle.name
            shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        if sha256_file(temporary_name) != sha256_file(source):
            raise OSError(f"Hash mismatch while staging canonical artifact {target.name}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite canonical artifact: {target}")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def promote_validated_production(
    run: RunContext,
    artifacts: Mapping[str | Path, str | Path],
    *,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Copy validated production artifacts to canonical files under ``data/``.

    ``artifacts`` maps run-relative source names to data-root-relative canonical
    names.  Canonical names must be direct children of ``data/`` with a CSV,
    JSON, or TeX suffix.  All conflicts are checked before any copy begins.
    """

    final_path = run.path("final_manifest.json")
    if not final_path.is_file():
        raise RuntimeError("Cannot promote a run without final_manifest.json")
    with final_path.open("r", encoding="utf-8") as handle:
        final_manifest = json.load(handle, object_hook=numpy_object_hook)
    if run.mode != "production" or final_manifest.get("mode") != "production":
        raise RuntimeError("Only production runs may be promoted")
    if final_manifest.get("status") != "validated":
        raise RuntimeError("Only a production run with status='validated' may be promoted")
    if not artifacts:
        raise ValueError("At least one artifact mapping is required")

    prepared: list[tuple[Path, Path, str]] = []
    seen_targets: set[Path] = set()
    recorded_outputs = final_manifest.get("output_hashes", {})
    for source_relative, target_relative in artifacts.items():
        source = run.path(source_relative)
        source_label = source.relative_to(run.run_dir).as_posix()
        target_relative_path = Path(target_relative)
        if (
            target_relative_path.is_absolute()
            or len(target_relative_path.parts) != 1
            or target_relative_path.name in {"", ".", ".."}
        ):
            raise ValueError(f"Canonical artifact must be a direct data/ child: {target_relative}")
        target = _safe_child(run.canonical_root, target_relative_path)
        if target.suffix.lower() not in PROMOTABLE_SUFFIXES:
            raise ValueError(f"Unsupported canonical artifact suffix: {target.name}")
        if source.suffix.lower() != target.suffix.lower():
            raise ValueError(f"Source/target suffix mismatch: {source.name} -> {target.name}")
        if not source.is_file():
            raise FileNotFoundError(f"Missing raw artifact: {source}")
        recorded = recorded_outputs.get(source_label)
        if not isinstance(recorded, Mapping):
            raise RuntimeError(
                f"Raw artifact was not sealed into final_manifest.json: {source_label}"
            )
        current_hash = sha256_file(source)
        if current_hash != recorded.get("sha256"):
            raise RuntimeError(
                f"Raw artifact changed after validation: {source_label}"
            )
        if target in seen_targets:
            raise ValueError(f"Duplicate canonical target: {target}")
        seen_targets.add(target)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite canonical artifact: {target}")
        prepared.append((source, target, source_label))

    promoted: dict[str, dict[str, Any]] = {}
    for source, target, source_label in prepared:
        _atomic_copy(source, target, overwrite=overwrite)
        promoted[target.name] = {
            "source": source_label,
            "source_sha256": sha256_file(source),
            "canonical_sha256": sha256_file(target),
            "bytes": target.stat().st_size,
        }
    promotion_record = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run.run_id,
        "status": "promoted",
        "timestamps": dict(zip(("promoted_utc", "promoted_local"), _timestamp_pair())),
        "overwrite_existing_canonical_files": overwrite,
        "artifacts": promoted,
    }
    run.write_json("promotion_manifest.json", promotion_record)
    return promoted


def latex_scientific(value: float, significant_digits: int = 3) -> str:
    """Format a finite real number as TeX scientific notation, without ``$``."""

    number = float(value)
    if not math.isfinite(number):
        raise ValueError("LaTeX numerical results must be finite")
    if significant_digits < 1:
        raise ValueError("significant_digits must be positive")
    if number == 0.0:
        return "0"
    mantissa_text, exponent_text = f"{number:.{significant_digits - 1}e}".split("e")
    mantissa_text = mantissa_text.rstrip("0").rstrip(".")
    exponent = int(exponent_text)
    return rf"{mantissa_text}\times 10^{{{exponent}}}"


def latex_number(
    value: float,
    significant_digits: int = 3,
    *,
    scientific_below: float = 1.0e-3,
    scientific_at_or_above: float = 1.0e4,
) -> str:
    """Format a finite number for LaTeX, selecting scientific form by scale."""

    number = float(value)
    if not math.isfinite(number):
        raise ValueError("LaTeX numerical results must be finite")
    magnitude = abs(number)
    if magnitude != 0.0 and (
        magnitude < scientific_below or magnitude >= scientific_at_or_above
    ):
        return latex_scientific(number, significant_digits)
    return f"{number:.{significant_digits}g}"


def _self_test() -> None:
    """Exercise serialization and promotion wholly inside a temporary tree."""

    with tempfile.TemporaryDirectory(prefix="numerics_io_selftest_") as temporary:
        root = Path(temporary)
        data_root = root / "data"
        source = root / "source.py"
        source.write_text("print('self-test source')\n", encoding="utf-8")
        config = {"alpha": np.float64(0.2), "count": np.int64(3)}
        context = create_run(
            data_root=data_root,
            mode="production",
            seed=20260713,
            config=config,
            source_files={"source.py": source},
            command=[sys.executable, "numerics_io.py", "--self-test"],
            cwd=root,
            run_id="selftest_production_run",
        )
        payload = {
            "scalar": np.float64(1.25),
            "complex": 2.0 - 3.0j,
            "array": np.array([[1.0 + 2.0j, 3.0 - 4.0j]]),
            "nonfinite": np.inf,
        }
        payload_path = context.write_json("payload.json", payload)
        with payload_path.open("r", encoding="utf-8") as handle:
            decoded = json.load(handle, object_hook=numpy_object_hook)
        assert decoded["complex"] == payload["complex"]
        assert np.array_equal(decoded["array"], payload["array"])
        assert math.isinf(decoded["nonfinite"])

        csv_path = context.write_csv(
            "results.csv",
            [
                {"case": "one", "value": np.float64(1.0e-8), "z": 1.0 + 2.0j},
                {"case": "two", "value": np.float64(2.0e-8), "z": 0.0j},
            ],
        )
        assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "case,value,z"
        try:
            context.write_json("payload.json", payload)
        except FileExistsError:
            pass
        else:  # pragma: no cover - assertion path
            raise AssertionError("Raw artifact overwrite was not rejected")

        tex_path = context.write_text(
            "numerical_results.tex",
            rf"\newcommand{{\SelfTestError}}{{{latex_scientific(1.25e-8, 3)}}}\n",
        )
        context.finalize("validated")
        promoted = promote_validated_production(
            context,
            {
                "payload.json": "numerical_summary.json",
                "results.csv": "radial_sdp_results.csv",
                "numerical_results.tex": "numerical_results.tex",
            },
        )
        assert promoted["numerical_summary.json"]["source_sha256"] == sha256_file(
            data_root / "numerical_summary.json"
        )
        assert context.run_dir.is_dir()
        assert (context.run_dir / "payload.json").is_file()
        assert not (Path.cwd() / "data" / "selftest_production_run").exists()
        try:
            create_run(
                data_root=data_root,
                mode="production",
                seed=20260713,
                config=config,
                source_files={"source.py": source},
                run_id="selftest_production_run",
            )
        except FileExistsError:
            pass
        else:  # pragma: no cover - assertion path
            raise AssertionError("Existing run_id was not rejected")
        assert latex_scientific(-1.25e-8, 3) == r"-1.25\times 10^{-8}"
        assert "$" not in latex_scientific(1.0e-8)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run an isolated smoke test in a temporary directory",
    )
    arguments = parser.parse_args(argv)
    if not arguments.self_test:
        parser.error("no action selected; use --self-test")
    _self_test()
    print("numerics_io self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
