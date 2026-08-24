"""Result writing utilities for the numerical reproduction scripts."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import secrets
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


JSON_TAG = "__numerics_type__"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PROMOTABLE_SUFFIXES = {".csv", ".json", ".tex"}


def _json_compatible(value: Any) -> Any:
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
        return value.as_posix()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return _json_compatible(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_json_compatible(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    raise TypeError(f"Unsupported JSON value of type {type(value).__name__}")


def _json_text(value: Any) -> str:
    return json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"


def _safe_child(root: Path, relative: str | Path) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise ValueError(f"Absolute output path is not allowed: {relative}")
    base = root.resolve(strict=False)
    target = (base / relative_path).resolve(strict=False)
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Output path escapes its run directory: {relative}") from exc
    return target


def _write_once(target: Path, text: str, root: Path) -> Path:
    target = _safe_child(root, target.relative_to(root))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return target


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".17g") if math.isfinite(value) else _json_text(value).strip()
    if isinstance(value, str):
        return value
    return json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_environment() -> dict[str, Any]:
    packages = {
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
        "cvxpy": _package_version("cvxpy"),
    }
    installed_solvers: list[str] = []
    solver_versions: dict[str, dict[str, str | None]] = {}
    try:
        import cvxpy as cp

        installed_solvers = sorted(cp.installed_solvers())
        packages["cvxpy"] = cp.__version__
        distributions = {"CLARABEL": "clarabel", "SCS": "scs"}
        solver_versions = {
            solver: {
                "distribution": distributions.get(solver, solver.lower()),
                "version": _package_version(distributions.get(solver, solver.lower())),
            }
            for solver in installed_solvers
        }
    except Exception:
        pass
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "packages": packages,
        "installed_solvers": installed_solvers,
        "solver_versions": solver_versions,
    }


def _timestamp_pair() -> tuple[str, str]:
    now_utc = datetime.now(timezone.utc)
    return now_utc.isoformat(), now_utc.astimezone().isoformat()


def _command_record(command: str | Sequence[str] | None) -> dict[str, Any]:
    if command is None:
        argv = [Path(sys.executable).name, *sys.argv]
    elif isinstance(command, str):
        return {"argv": None, "display": command}
    else:
        argv = [str(item) for item in command]
    return {"argv": argv, "display": " ".join(argv)}


def generate_run_id(mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{mode}_{secrets.token_hex(3)}"


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    canonical_root: Path
    mode: str
    seed: int
    command: dict[str, Any]
    started_utc: str
    started_local: str
    _finalized: bool = field(default=False, repr=False)

    def path(self, relative: str | Path) -> Path:
        return _safe_child(self.run_dir, relative)

    def write_json(self, relative: str | Path, value: Any) -> Path:
        return _write_once(self.path(relative), _json_text(value), self.run_dir)

    def write_text(self, relative: str | Path, value: str) -> Path:
        return _write_once(self.path(relative), value, self.run_dir)

    def write_csv(
        self,
        relative: str | Path,
        rows: Iterable[Mapping[str, Any]],
        *,
        fieldnames: Sequence[str] | None = None,
    ) -> Path:
        records = list(rows)
        if fieldnames is None:
            keys = {str(key) for row in records for key in row}
            fieldnames = sorted(keys)
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({key: _csv_cell(row.get(key)) for key in fieldnames})
        return target

    def finalize(
        self,
        status: str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        if self._finalized:
            raise FileExistsError("This run is already finalized")
        ended_utc, ended_local = _timestamp_pair()
        record: dict[str, Any] = {
            "run_id": self.run_id,
            "mode": self.mode,
            "seed": self.seed,
            "status": status,
            "timestamps": {
                "started_utc": self.started_utc,
                "started_local": self.started_local,
                "ended_utc": ended_utc,
                "ended_local": ended_local,
            },
        }
        if extra:
            record.update(extra)
        target = self.write_json("status.json", record)
        self._finalized = True
        return target


def create_run(
    *,
    data_root: str | Path,
    canonical_root: str | Path,
    mode: str,
    seed: int,
    config: Any,
    command: str | Sequence[str] | None = None,
    run_id: str | None = None,
) -> RunContext:
    if mode not in {"pilot", "production", "selftest"}:
        raise ValueError("mode must be pilot, production, or selftest")
    identifier = run_id or generate_run_id(mode)
    if not RUN_ID_PATTERN.fullmatch(identifier):
        raise ValueError(f"Unsafe run_id: {identifier!r}")
    runs_root = Path(data_root).resolve(strict=False) / "numerical_runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / identifier
    run_dir.mkdir(exist_ok=False)
    started_utc, started_local = _timestamp_pair()
    context = RunContext(
        run_id=identifier,
        run_dir=run_dir,
        canonical_root=Path(canonical_root).resolve(strict=False),
        mode=mode,
        seed=int(seed),
        command=_command_record(command),
        started_utc=started_utc,
        started_local=started_local,
    )
    context.write_json(
        "run_info.json",
        {
            "run_id": identifier,
            "mode": mode,
            "seed": int(seed),
            "command": context.command,
            "timestamps": {
                "started_utc": started_utc,
                "started_local": started_local,
            },
            "environment": capture_environment(),
            "config": config,
        },
    )
    return context


def promote_validated_production(
    run: RunContext,
    artifacts: Mapping[str | Path, str | Path],
) -> dict[str, dict[str, Any]]:
    with run.path("status.json").open("r", encoding="utf-8") as handle:
        status = json.load(handle)
    if run.mode != "production" or status.get("status") != "validated":
        raise RuntimeError("Only a validated production run can be promoted")
    prepared: list[tuple[Path, Path]] = []
    for source_name, target_name in artifacts.items():
        source = run.path(source_name)
        target_relative = Path(target_name)
        if target_relative.is_absolute() or len(target_relative.parts) != 1:
            raise ValueError(f"Invalid promoted filename: {target_name}")
        target = _safe_child(run.canonical_root, target_relative)
        if source.suffix.lower() not in PROMOTABLE_SUFFIXES:
            raise ValueError(f"Unsupported output type: {source.suffix}")
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        prepared.append((source, target))
    promoted: dict[str, dict[str, Any]] = {}
    for source, target in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        promoted[target.name] = {"source": source.name, "bytes": target.stat().st_size}
    run.write_json("promotion.json", {"run_id": run.run_id, "artifacts": promoted})
    return promoted


def latex_scientific(value: float, significant_digits: int = 3) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("LaTeX numerical results must be finite")
    if number == 0.0:
        return "0"
    mantissa, exponent = f"{number:.{significant_digits - 1}e}".split("e")
    return rf"{mantissa.rstrip('0').rstrip('.')}\times 10^{{{int(exponent)}}}"


def latex_number(
    value: float,
    significant_digits: int = 3,
    *,
    scientific_below: float = 1.0e-3,
    scientific_at_or_above: float = 1.0e4,
) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("LaTeX numerical results must be finite")
    magnitude = abs(number)
    if magnitude and (magnitude < scientific_below or magnitude >= scientific_at_or_above):
        return latex_scientific(number, significant_digits)
    return f"{number:.{significant_digits}g}"


def _self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="numerics_io_") as temporary:
        root = Path(temporary)
        context = create_run(
            data_root=root / "results",
            canonical_root=root / "data" / "summaries",
            mode="production",
            seed=20260713,
            config={"alpha": np.float64(0.2)},
            command=["python", "verify_numerics.py"],
            run_id="io_test",
        )
        context.write_json("summary.json", {"array": np.arange(3), "z": 1 + 2j})
        context.write_csv("results.csv", [{"case": 1, "value": np.float64(0.5)}])
        context.write_text("results.tex", "\\newcommand{\\Result}{0.5}\n")
        context.finalize("validated")
        promoted = promote_validated_production(
            context,
            {
                "summary.json": "summary.json",
                "results.csv": "results.csv",
                "results.tex": "results.tex",
            },
        )
        assert set(promoted) == {"summary.json", "results.csv", "results.tex"}


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if not args.self_test:
        parser.error("use --self-test")
    _self_test()
    print("numerics_io self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
