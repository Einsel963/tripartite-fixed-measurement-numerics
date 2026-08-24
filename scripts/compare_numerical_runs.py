"""Compare two sealed numerical-run directories for reproducibility.

The comparison is semantic rather than byte-for-byte.  Run identifiers,
timestamps, elapsed/solve/setup times are ignored, while solver iteration
counts are retained as non-fatal metadata differences.  Sampled inputs,
classification and pass/status fields, scientific values, summary metrics,
and generated manuscript macros are compared explicitly.

Examples
--------
``python scripts/compare_numerical_runs.py RUN_A RUN_B``

``python scripts/compare_numerical_runs.py RUN_A RUN_B --output report.json``

``python scripts/compare_numerical_runs.py --self-test``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
DEFAULT_ATOL = 1.0e-12
DEFAULT_RTOL = 1.0e-12
MAX_REPORTED_DIFFERENCES = 500

REQUIRED_NUMERICAL_SOURCE_LABELS = frozenset(
    {"core", "optim", "io", "driver", "config"}
)

# These sources may legitimately be rewritten after a production run has
# generated the values that are inserted into the paper.  Analytic source
# sections (II--V), the bibliography, and all numerical code remain protected.
ALLOWED_PRESENTATION_SOURCE_DRIFT = frozenset(
    {
        "main",
        "section_i",
        "introduction",
        "section_vi",
        "appendix_numerics",
        "discussion",
        "readme",
        "scripts_readme",
    }
)

COMPLETED_STATUSES = frozenset(
    {"pilot_complete", "pilot_failed", "validated", "validation_failed"}
)

REQUIRED_ARTIFACTS = (
    "seed_streams.json",
    "numerical_summary.json",
    "numerical_results.tex",
)

BASE_KEY_FIELDS = ("case_id", "experiment")
DISAMBIGUATING_KEY_FIELDS = (
    "solver",
    "region",
    "partition",
    "cut",
    "ensemble",
    "case_kind",
    "functional",
    "reduction_type",
    "setting",
    "secondary_crosscheck",
    "remaining_party",
    "degenerate_party",
    "degenerate_signs",
)

IGNORED_FIELDS = frozenset(
    {
        "run_id",
        "timestamp",
        "timestamps",
        "started_utc",
        "started_local",
        "ended_utc",
        "ended_local",
        "elapsed",
        "elapsed_seconds",
        "solve_time",
        "setup_time",
        "solver_solve_time",
        "solver_setup_time",
    }
)

STATUS_FIELDS = frozenset(
    {
        "pass",
        "passed",
        "status",
        "solver_status",
        "source_solver_status",
        "failure_reason",
        "outside_rejection_message",
        "eligible_for_promotion",
    }
)

CLASSIFICATION_FIELDS = frozenset(
    {
        "region",
        "outside_rejected",
        "case_kind",
        "reduction_type",
        "near_endpoint",
    }
)

SAMPLED_INPUT_FIELDS = frozenset(
    {
        "seed",
        "master_seed",
        "angles",
        "angle",
        "direction",
        "full_direction",
        "reduced_direction",
        "coefficients",
        "setting",
        "setting_index",
        "configuration_index",
        "ensemble",
        "functional",
        "case_kind",
        "partition",
        "cut",
        "n",
        "omega",
        "w",
        "gamma",
        "weights",
        "phases",
        "degenerate_signs",
        "remaining_party",
        "remaining_party_index",
        "near_singular_party",
        "near_endpoint",
        "endpoint_distance",
        "remaining_angle",
    }
)

MACRO_PATTERN = re.compile(
    r"^\s*\\providecommand\s*\{\\([A-Za-z@]+)\}\s*\{(.*)\}\s*$"
)
INTEGER_PATTERN = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
FLOAT_PATTERN = re.compile(
    r"^[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?$"
)
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


class ComparisonInputError(RuntimeError):
    """Raised when a supplied raw run is missing or malformed."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ComparisonInputError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json(token: str) -> None:
    raise ComparisonInputError(f"non-finite untagged JSON constant: {token}")


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            return json.load(
                handle,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json,
            )
    except ComparisonInputError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonInputError(f"cannot read JSON {path}: {exc}") from exc


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(chunk_size), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ComparisonInputError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _parse_csv_cell(text: str) -> Any:
    if text == "":
        return None
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if INTEGER_PATTERN.fullmatch(text):
        try:
            return int(text)
        except ValueError:
            pass
    if FLOAT_PATTERN.fullmatch(text):
        try:
            value = float(text)
        except ValueError:
            pass
        else:
            if math.isfinite(value):
                return value
    if text[:1] in {"[", "{"}:
        try:
            return json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json,
            )
        except (json.JSONDecodeError, ComparisonInputError):
            # A human-readable string may legitimately begin with a brace.
            # Only canonical compound cells produced by numerics_io decode.
            pass
    return text


def _load_csv(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ComparisonInputError(f"CSV has no header: {path}")
            fieldnames = [str(name) for name in reader.fieldnames]
            if len(fieldnames) != len(set(fieldnames)):
                raise ComparisonInputError(f"CSV has duplicate columns: {path}")
            rows: list[dict[str, Any]] = []
            for line_number, raw in enumerate(reader, start=2):
                if None in raw:
                    raise ComparisonInputError(
                        f"CSV row {line_number} has extra cells: {path}"
                    )
                rows.append(
                    {
                        str(key): _parse_csv_cell(value or "")
                        for key, value in raw.items()
                    }
                )
            return fieldnames, rows
    except ComparisonInputError:
        raise
    except (OSError, csv.Error) as exc:
        raise ComparisonInputError(f"cannot read CSV {path}: {exc}") from exc


def _parse_macros(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ComparisonInputError(f"cannot read TeX macros {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        match = MACRO_PATTERN.fullmatch(line)
        if match is None:
            raise ComparisonInputError(
                f"unrecognized line {line_number} in generated macro file {path}"
            )
        name, value = match.groups()
        if name in macros:
            raise ComparisonInputError(
                f"duplicate generated macro {name!r} in {path}"
            )
        macros[name] = value
    if not macros:
        raise ComparisonInputError(f"generated macro file is empty: {path}")
    return macros


def _normal_field_name(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def _nearest_field(path: Sequence[str]) -> str:
    for part in reversed(path):
        if not (part.startswith("[") and part.endswith("]")):
            return _normal_field_name(part)
    return ""


def _is_ignored(path: Sequence[str]) -> bool:
    field = _nearest_field(path)
    return field in IGNORED_FIELDS or field.startswith("timestamp_")


def _is_iteration_metadata(path: Sequence[str]) -> bool:
    field = _nearest_field(path)
    return (
        field in {"nit", "num_iters", "solver_iterations"}
        or field.endswith("_iterations")
        or field.endswith("_iteration_count")
    )


def _category_for_path(path: Sequence[str]) -> str:
    fields = [_normal_field_name(part) for part in path if not part.startswith("[")]
    leaf = fields[-1] if fields else ""
    if leaf in STATUS_FIELDS or leaf.endswith("_status"):
        return "status"
    if leaf in CLASSIFICATION_FIELDS or "classification" in leaf:
        return "classification"
    if (
        leaf in SAMPLED_INPUT_FIELDS
        or leaf.endswith("_angles")
        or leaf.endswith("_direction")
        or leaf.endswith("_coefficients")
        or leaf.endswith("_weights")
        or leaf.endswith("_phases")
    ):
        return "sampled_input"
    return "scientific"


def _short_value(value: Any, limit: int = 24) -> Any:
    if isinstance(value, list) and len(value) > limit:
        return {"length": len(value), "preview": value[:limit]}
    if isinstance(value, dict) and len(value) > limit:
        keys = sorted(value)[:limit]
        return {"key_count": len(value), "preview": {key: value[key] for key in keys}}
    if isinstance(value, str) and len(value) > 500:
        return value[:500] + "..."
    return value


def _row_key_json(row_key: tuple[Any, ...] | None, fields: Sequence[str]) -> Any:
    if row_key is None:
        return None
    return {field: value for field, value in zip(fields, row_key)}


class DifferenceAccumulator:
    """Collect bounded details while retaining complete difference counts."""

    def __init__(self, max_details: int = MAX_REPORTED_DIFFERENCES):
        self.max_details = int(max_details)
        self.fatal_count = 0
        self.metadata_count = 0
        self.ignored_count = 0
        self.fatal_by_category: dict[str, int] = {}
        self.fatal_details: list[dict[str, Any]] = []
        self.metadata_details: list[dict[str, Any]] = []

    def fatal(
        self,
        *,
        artifact: str,
        path: Sequence[str],
        category: str,
        message: str,
        left: Any = None,
        right: Any = None,
        row_key: tuple[Any, ...] | None = None,
        key_fields: Sequence[str] = (),
        absolute_difference: float | None = None,
        relative_difference: float | None = None,
    ) -> None:
        self.fatal_count += 1
        self.fatal_by_category[category] = (
            self.fatal_by_category.get(category, 0) + 1
        )
        if len(self.fatal_details) >= self.max_details:
            return
        detail: dict[str, Any] = {
            "artifact": artifact,
            "path": ".".join(path),
            "category": category,
            "message": message,
            "left": _short_value(left),
            "right": _short_value(right),
        }
        rendered_key = _row_key_json(row_key, key_fields)
        if rendered_key is not None:
            detail["row_key"] = rendered_key
        if absolute_difference is not None:
            detail["absolute_difference"] = absolute_difference
        if relative_difference is not None:
            detail["relative_difference"] = relative_difference
        self.fatal_details.append(detail)

    def metadata(
        self,
        *,
        artifact: str,
        path: Sequence[str],
        message: str,
        left: Any,
        right: Any,
        row_key: tuple[Any, ...] | None = None,
        key_fields: Sequence[str] = (),
    ) -> None:
        self.metadata_count += 1
        if len(self.metadata_details) >= self.max_details:
            return
        detail: dict[str, Any] = {
            "artifact": artifact,
            "path": ".".join(path),
            "category": "metadata",
            "message": message,
            "left": _short_value(left),
            "right": _short_value(right),
        }
        rendered_key = _row_key_json(row_key, key_fields)
        if rendered_key is not None:
            detail["row_key"] = rendered_key
        self.metadata_details.append(detail)


def _exactly_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _exactly_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _exactly_equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def _compare_values(
    left: Any,
    right: Any,
    *,
    accumulator: DifferenceAccumulator,
    artifact: str,
    path: tuple[str, ...] = (),
    atol: float,
    rtol: float,
    row_key: tuple[Any, ...] | None = None,
    key_fields: Sequence[str] = (),
    force_exact: bool = False,
) -> None:
    if _is_ignored(path):
        accumulator.ignored_count += 1
        return
    if _is_iteration_metadata(path):
        if not _exactly_equal(left, right):
            accumulator.metadata(
                artifact=artifact,
                path=path,
                message="solver/optimizer iteration metadata differs",
                left=left,
                right=right,
                row_key=row_key,
                key_fields=key_fields,
            )
        return

    category = _category_for_path(path)
    exact = force_exact or category in {"sampled_input", "classification", "status"}

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left_keys = set(left)
        right_keys = set(right)
        for key in sorted(left_keys | right_keys, key=str):
            child_path = (*path, str(key))
            if _is_ignored(child_path):
                accumulator.ignored_count += 1
                continue
            if key not in left or key not in right:
                if _is_iteration_metadata(child_path):
                    accumulator.metadata(
                        artifact=artifact,
                        path=child_path,
                        message="iteration metadata field is present on only one side",
                        left=left.get(key),
                        right=right.get(key),
                        row_key=row_key,
                        key_fields=key_fields,
                    )
                else:
                    accumulator.fatal(
                        artifact=artifact,
                        path=child_path,
                        category="structure",
                        message="field is present on only one side",
                        left=left.get(key),
                        right=right.get(key),
                        row_key=row_key,
                        key_fields=key_fields,
                    )
                continue
            _compare_values(
                left[key],
                right[key],
                accumulator=accumulator,
                artifact=artifact,
                path=child_path,
                atol=atol,
                rtol=rtol,
                row_key=row_key,
                key_fields=key_fields,
                force_exact=exact,
            )
        return

    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            accumulator.fatal(
                artifact=artifact,
                path=path,
                category="structure",
                message="array/list lengths differ",
                left=len(left),
                right=len(right),
                row_key=row_key,
                key_fields=key_fields,
            )
            return
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _compare_values(
                left_item,
                right_item,
                accumulator=accumulator,
                artifact=artifact,
                path=(*path, f"[{index}]"),
                atol=atol,
                rtol=rtol,
                row_key=row_key,
                key_fields=key_fields,
                force_exact=exact,
            )
        return

    if isinstance(left, bool) or isinstance(right, bool):
        if type(left) is not type(right) or left != right:
            accumulator.fatal(
                artifact=artifact,
                path=path,
                category=category,
                message="boolean values differ",
                left=left,
                right=right,
                row_key=row_key,
                key_fields=key_fields,
            )
        return

    numeric_types = (int, float)
    if isinstance(left, numeric_types) and isinstance(right, numeric_types):
        left_float = float(left)
        right_float = float(right)
        if exact:
            equal = type(left) is type(right) and left == right
        elif math.isnan(left_float) or math.isnan(right_float):
            equal = math.isnan(left_float) and math.isnan(right_float)
        elif math.isinf(left_float) or math.isinf(right_float):
            equal = left_float == right_float
        else:
            equal = math.isclose(
                left_float, right_float, rel_tol=rtol, abs_tol=atol
            )
        if not equal:
            absolute = (
                abs(left_float - right_float)
                if math.isfinite(left_float) and math.isfinite(right_float)
                else None
            )
            relative = None
            if absolute is not None:
                scale = max(abs(left_float), abs(right_float))
                relative = absolute / scale if scale else 0.0
            accumulator.fatal(
                artifact=artifact,
                path=path,
                category=category,
                message=(
                    "exact numeric values differ"
                    if exact
                    else "scientific values differ beyond atol/rtol"
                ),
                left=left,
                right=right,
                row_key=row_key,
                key_fields=key_fields,
                absolute_difference=absolute,
                relative_difference=relative,
            )
        return

    if type(left) is not type(right) or left != right:
        accumulator.fatal(
            artifact=artifact,
            path=path,
            category=category if type(left) is type(right) else "structure",
            message=("values differ" if type(left) is type(right) else "value types differ"),
            left=left,
            right=right,
            row_key=row_key,
            key_fields=key_fields,
        )


def _run_identity(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": str(run_dir),
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "status": manifest.get("status"),
    }


def _load_run(run_dir_value: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir_value).expanduser().resolve(strict=False)
    if not run_dir.is_dir():
        raise ComparisonInputError(f"run directory does not exist: {run_dir}")
    manifest_path = run_dir / "final_manifest.json"
    summary_path = run_dir / "numerical_summary.json"
    if not manifest_path.is_file():
        raise ComparisonInputError(f"missing final_manifest.json in {run_dir}")
    if not summary_path.is_file():
        raise ComparisonInputError(f"missing numerical_summary.json in {run_dir}")
    manifest = _load_json(manifest_path)
    summary = _load_json(summary_path)
    if not isinstance(manifest, dict) or not isinstance(summary, dict):
        raise ComparisonInputError(f"manifest and summary must be JSON objects: {run_dir}")
    if manifest.get("manifest_kind") != "final":
        raise ComparisonInputError(f"manifest_kind is not 'final': {manifest_path}")
    output_hashes = manifest.get("output_hashes")
    if not isinstance(output_hashes, dict):
        raise ComparisonInputError(f"manifest has no output_hashes object: {manifest_path}")
    actual_csv = sorted(path.name for path in run_dir.glob("*.csv") if path.is_file())
    sealed_csv = sorted(
        str(name) for name in output_hashes if str(name).lower().endswith(".csv")
    )
    if not actual_csv and not sealed_csv:
        raise ComparisonInputError(f"run contains no CSV result artifacts: {run_dir}")
    csv_names = sorted(set(actual_csv) | set(sealed_csv))
    return {
        "dir": run_dir,
        "manifest": manifest,
        "summary": summary,
        "output_hashes": output_hashes,
        "actual_csv": actual_csv,
        "sealed_csv": sealed_csv,
        "csv_names": csv_names,
    }


def _verify_run_integrity(
    run: Mapping[str, Any], accumulator: DifferenceAccumulator, side: str
) -> dict[str, Any]:
    run_dir = Path(run["dir"])
    manifest = run["manifest"]
    summary = run["summary"]
    output_hashes = run["output_hashes"]
    artifact = f"{side}.integrity"
    verified = 0

    status = manifest.get("status")
    if status not in COMPLETED_STATUSES:
        accumulator.fatal(
            artifact=artifact,
            path=("status",),
            category="status",
            message="run does not have a completed raw-run status",
            left=status,
            right=sorted(COMPLETED_STATUSES),
        )

    for name in REQUIRED_ARTIFACTS:
        if name not in output_hashes:
            accumulator.fatal(
                artifact=artifact,
                path=("output_hashes", name),
                category="integrity",
                message="required artifact is not sealed by final_manifest",
                left=None,
                right=name,
            )

    if set(run["actual_csv"]) != set(run["sealed_csv"]):
        accumulator.fatal(
            artifact=artifact,
            path=("csv_artifacts",),
            category="integrity",
            message="actual and sealed CSV artifact sets differ",
            left=run["actual_csv"],
            right=run["sealed_csv"],
        )

    for name, record in sorted(output_hashes.items(), key=lambda item: str(item[0])):
        name_text = str(name)
        relative = Path(name_text)
        if relative.is_absolute() or ".." in relative.parts:
            accumulator.fatal(
                artifact=artifact,
                path=("output_hashes", name_text),
                category="integrity",
                message="sealed output path is not a safe relative path",
                left=record,
                right=None,
            )
            continue
        target = run_dir / relative
        if not target.is_file():
            accumulator.fatal(
                artifact=artifact,
                path=("output_hashes", name_text),
                category="integrity",
                message="sealed output is missing",
                left=record,
                right=None,
            )
            continue
        if not isinstance(record, dict):
            accumulator.fatal(
                artifact=artifact,
                path=("output_hashes", name_text),
                category="integrity",
                message="sealed output record is not an object",
                left=record,
                right=None,
            )
            continue
        actual_sha = _sha256_file(target)
        actual_bytes = target.stat().st_size
        if record.get("sha256") != actual_sha or record.get("bytes") != actual_bytes:
            accumulator.fatal(
                artifact=artifact,
                path=("output_hashes", name_text),
                category="integrity",
                message="sealed output hash or byte count does not match the file",
                left=record,
                right={"sha256": actual_sha, "bytes": actual_bytes},
            )
        else:
            verified += 1

    internal_checks = {
        "manifest_summary_run_id": manifest.get("run_id") == summary.get("run_id"),
        "manifest_summary_mode": manifest.get("mode") == summary.get("mode"),
        "manifest_summary_seed": manifest.get("seed") == summary.get("master_seed"),
        "manifest_summary_config_hash": manifest.get("config_hash_sha256")
        == summary.get("config_hash_sha256"),
    }
    for name, passed in internal_checks.items():
        if not passed:
            accumulator.fatal(
                artifact=artifact,
                path=(name,),
                category="integrity",
                message="manifest and numerical_summary disagree internally",
                left={
                    "run_id": manifest.get("run_id"),
                    "mode": manifest.get("mode"),
                    "seed": manifest.get("seed"),
                    "config_hash": manifest.get("config_hash_sha256"),
                },
                right={
                    "run_id": summary.get("run_id"),
                    "mode": summary.get("mode"),
                    "seed": summary.get("master_seed"),
                    "config_hash": summary.get("config_hash_sha256"),
                },
            )
    return {
        "sealed_output_count": len(output_hashes),
        "verified_output_count": verified,
        "csv_artifacts": run["csv_names"],
        "internal_checks": internal_checks,
    }


def _source_digest(entry: Any) -> Any:
    if isinstance(entry, Mapping):
        return entry.get("sha256")
    return None


def _compare_provenance(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    accumulator: DifferenceAccumulator,
    allow_source_drift: bool,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    left_manifest = left["manifest"]
    right_manifest = right["manifest"]
    result: dict[str, Any] = {}

    left_seed = left_manifest.get("seed")
    right_seed = right_manifest.get("seed")
    result["master_seed"] = {"left": left_seed, "right": right_seed}
    if type(left_seed) is not type(right_seed) or left_seed != right_seed:
        accumulator.fatal(
            artifact="provenance",
            path=("master_seed",),
            category="provenance",
            message="master seeds differ",
            left=left_seed,
            right=right_seed,
        )

    left_hash = left_manifest.get("config_hash_sha256")
    right_hash = right_manifest.get("config_hash_sha256")
    result["config_hash_sha256"] = {"left": left_hash, "right": right_hash}
    for side, digest in (("left", left_hash), ("right", right_hash)):
        if not isinstance(digest, str) or SHA256_PATTERN.fullmatch(digest) is None:
            accumulator.fatal(
                artifact="provenance",
                path=("config_hash_sha256", side),
                category="provenance",
                message="configuration hash is not a 64-digit SHA-256 value",
                left=digest if side == "left" else None,
                right=digest if side == "right" else None,
            )
    if left_hash != right_hash:
        accumulator.fatal(
            artifact="provenance",
            path=("config_hash_sha256",),
            category="provenance",
            message="configuration hashes differ",
            left=left_hash,
            right=right_hash,
        )
        _compare_values(
            left_manifest.get("config"),
            right_manifest.get("config"),
            accumulator=accumulator,
            artifact="provenance.config",
            path=("config",),
            atol=atol,
            rtol=rtol,
            force_exact=True,
        )

    left_sources = left_manifest.get("source_hashes")
    right_sources = right_manifest.get("source_hashes")
    if not isinstance(left_sources, dict) or not isinstance(right_sources, dict):
        accumulator.fatal(
            artifact="provenance",
            path=("source_hashes",),
            category="provenance",
            message="one or both source_hashes values are not objects",
            left=left_sources,
            right=right_sources,
        )
        left_sources = left_sources if isinstance(left_sources, dict) else {}
        right_sources = right_sources if isinstance(right_sources, dict) else {}

    missing_required: dict[str, list[str]] = {"left": [], "right": []}
    for label in sorted(REQUIRED_NUMERICAL_SOURCE_LABELS):
        if label not in left_sources:
            missing_required["left"].append(label)
        if label not in right_sources:
            missing_required["right"].append(label)
    if missing_required["left"] or missing_required["right"]:
        accumulator.fatal(
            artifact="provenance",
            path=("source_hashes", "required_numerical_sources"),
            category="provenance",
            message="required numerical source labels are missing",
            left=missing_required["left"],
            right=missing_required["right"],
        )

    exact_labels: list[str] = []
    allowed_differences: list[dict[str, Any]] = []
    source_labels = sorted(set(left_sources) | set(right_sources))
    for label in source_labels:
        if label not in left_sources or label not in right_sources:
            accumulator.fatal(
                artifact="provenance",
                path=("source_hashes", label),
                category="provenance",
                message="source label is present on only one side",
                left=left_sources.get(label),
                right=right_sources.get(label),
            )
            continue
        left_digest = _source_digest(left_sources[label])
        right_digest = _source_digest(right_sources[label])
        if (
            not isinstance(left_digest, str)
            or not isinstance(right_digest, str)
            or SHA256_PATTERN.fullmatch(left_digest) is None
            or SHA256_PATTERN.fullmatch(right_digest) is None
        ):
            accumulator.fatal(
                artifact="provenance",
                path=("source_hashes", label),
                category="provenance",
                message="source entry lacks a valid 64-digit SHA-256 string",
                left=left_sources[label],
                right=right_sources[label],
            )
            continue
        if left_digest == right_digest:
            exact_labels.append(label)
            continue
        difference = {
            "label": label,
            "left_sha256": left_digest,
            "right_sha256": right_digest,
            "left_path": (
                left_sources[label].get("path")
                if isinstance(left_sources[label], Mapping)
                else None
            ),
            "right_path": (
                right_sources[label].get("path")
                if isinstance(right_sources[label], Mapping)
                else None
            ),
        }
        if allow_source_drift and label in ALLOWED_PRESENTATION_SOURCE_DRIFT:
            allowed_differences.append(difference)
        else:
            accumulator.fatal(
                artifact="provenance",
                path=("source_hashes", label, "sha256"),
                category="provenance",
                message=(
                    "source hash differs; --allow-source-drift was not supplied"
                    if label in ALLOWED_PRESENTATION_SOURCE_DRIFT
                    else "protected analytical/numerical source hash differs"
                ),
                left=left_digest,
                right=right_digest,
            )

    result["source_hashes"] = {
        "exact_labels": exact_labels,
        "required_numerical_labels": sorted(REQUIRED_NUMERICAL_SOURCE_LABELS),
        "allow_source_drift": allow_source_drift,
        "allowed_presentation_labels": sorted(ALLOWED_PRESENTATION_SOURCE_DRIFT),
        "allowed_differences": allowed_differences,
    }
    return result


def _key_fields_for_csv(
    left_fields: Sequence[str], right_fields: Sequence[str]
) -> list[str]:
    union = set(left_fields) | set(right_fields)
    fields = list(BASE_KEY_FIELDS)
    fields.extend(field for field in DISAMBIGUATING_KEY_FIELDS if field in union)
    return fields


def _row_key(row: Mapping[str, Any], fields: Sequence[str]) -> tuple[Any, ...]:
    return tuple(row.get(field) for field in fields)


def _index_rows(
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
    *,
    artifact: str,
    side: str,
    accumulator: DifferenceAccumulator,
) -> dict[str, tuple[tuple[Any, ...], Mapping[str, Any]]]:
    indexed: dict[str, tuple[tuple[Any, ...], Mapping[str, Any]]] = {}
    for index, row in enumerate(rows):
        key = _row_key(row, fields)
        canonical_key = _canonical(list(key))
        if canonical_key in indexed:
            accumulator.fatal(
                artifact=artifact,
                path=(side, f"row[{index}]"),
                category="structure",
                message="duplicate stable row key",
                left=_row_key_json(indexed[canonical_key][0], fields),
                right=_row_key_json(key, fields),
            )
            continue
        indexed[canonical_key] = (key, row)
    return indexed


def _compare_csv_artifact(
    name: str,
    left_run: Mapping[str, Any],
    right_run: Mapping[str, Any],
    *,
    accumulator: DifferenceAccumulator,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    artifact = f"csv:{name}"
    left_path = Path(left_run["dir"]) / name
    right_path = Path(right_run["dir"]) / name
    before_fatal = accumulator.fatal_count
    before_metadata = accumulator.metadata_count
    if not left_path.is_file() or not right_path.is_file():
        accumulator.fatal(
            artifact=artifact,
            path=("file",),
            category="structure",
            message="CSV artifact is present on only one side",
            left=left_path.is_file(),
            right=right_path.is_file(),
        )
        return {
            "rows_left": None,
            "rows_right": None,
            "key_fields": [],
            "fatal_differences": accumulator.fatal_count - before_fatal,
            "metadata_differences": accumulator.metadata_count - before_metadata,
        }

    left_fields, left_rows = _load_csv(left_path)
    right_fields, right_rows = _load_csv(right_path)
    left_set = set(left_fields)
    right_set = set(right_fields)
    if left_set != right_set:
        accumulator.fatal(
            artifact=artifact,
            path=("columns",),
            category="structure",
            message="CSV column sets differ",
            left=sorted(left_set),
            right=sorted(right_set),
        )
    elif left_fields != right_fields:
        accumulator.metadata(
            artifact=artifact,
            path=("columns",),
            message="CSV column order differs but the column sets agree",
            left=left_fields,
            right=right_fields,
        )

    key_fields = _key_fields_for_csv(left_fields, right_fields)
    for field in BASE_KEY_FIELDS:
        if field not in left_set or field not in right_set:
            accumulator.fatal(
                artifact=artifact,
                path=("key_fields", field),
                category="structure",
                message="required stable key field is missing",
                left=field in left_set,
                right=field in right_set,
            )
    left_index = _index_rows(
        left_rows,
        key_fields,
        artifact=artifact,
        side="left",
        accumulator=accumulator,
    )
    right_index = _index_rows(
        right_rows,
        key_fields,
        artifact=artifact,
        side="right",
        accumulator=accumulator,
    )
    all_keys = sorted(set(left_index) | set(right_index))
    common = 0
    for canonical_key in all_keys:
        left_entry = left_index.get(canonical_key)
        right_entry = right_index.get(canonical_key)
        if left_entry is None or right_entry is None:
            key = (left_entry or right_entry)[0]
            accumulator.fatal(
                artifact=artifact,
                path=("rows",),
                category="structure",
                message="stable row key is present on only one side",
                left=left_entry is not None,
                right=right_entry is not None,
                row_key=key,
                key_fields=key_fields,
            )
            continue
        common += 1
        key, left_row = left_entry
        _, right_row = right_entry
        _compare_values(
            left_row,
            right_row,
            accumulator=accumulator,
            artifact=artifact,
            path=("row",),
            atol=atol,
            rtol=rtol,
            row_key=key,
            key_fields=key_fields,
        )

    return {
        "rows_left": len(left_rows),
        "rows_right": len(right_rows),
        "common_row_keys": common,
        "key_fields": key_fields,
        "fatal_differences": accumulator.fatal_count - before_fatal,
        "metadata_differences": accumulator.metadata_count - before_metadata,
    }


def _summary_without_rows(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Remove row duplications and run-specific invocation metadata.

    The sealed command records the run identifier and whether a validated run
    was promoted.  Those fields are intentionally different between a
    canonical run and an otherwise identical replay, whereas sampled inputs,
    source hashes, configuration, and all scientific outputs are compared
    elsewhere.
    """
    excluded = {"row_records", "command"}
    return {key: value for key, value in summary.items() if key not in excluded}


def _compare_macros(
    left_run: Mapping[str, Any],
    right_run: Mapping[str, Any],
    accumulator: DifferenceAccumulator,
) -> dict[str, Any]:
    left = _parse_macros(Path(left_run["dir"]) / "numerical_results.tex")
    right = _parse_macros(Path(right_run["dir"]) / "numerical_results.tex")
    ignored = {"NumericalRunId"}
    left_names = set(left) - ignored
    right_names = set(right) - ignored
    before = accumulator.fatal_count
    for name in sorted(left_names | right_names):
        if name not in left or name not in right:
            accumulator.fatal(
                artifact="numerical_results.tex",
                path=(name,),
                category="manuscript_metric",
                message="generated manuscript macro is present on only one side",
                left=left.get(name),
                right=right.get(name),
            )
        elif left[name] != right[name]:
            accumulator.fatal(
                artifact="numerical_results.tex",
                path=(name,),
                category="manuscript_metric",
                message="generated manuscript macro value differs",
                left=left[name],
                right=right[name],
            )
    return {
        "compared_macro_count": len(left_names | right_names),
        "ignored_macros": sorted(ignored & (set(left) | set(right))),
        "fatal_differences": accumulator.fatal_count - before,
    }


def compare_runs(
    left_dir: str | Path,
    right_dir: str | Path,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    allow_source_drift: bool = False,
    max_details: int = MAX_REPORTED_DIFFERENCES,
) -> dict[str, Any]:
    """Return a JSON-serializable semantic comparison report."""

    if not math.isfinite(atol) or atol < 0.0:
        raise ComparisonInputError("atol must be finite and nonnegative")
    if not math.isfinite(rtol) or rtol < 0.0:
        raise ComparisonInputError("rtol must be finite and nonnegative")
    if max_details < 1:
        raise ComparisonInputError("max_details must be positive")

    left = _load_run(left_dir)
    right = _load_run(right_dir)
    accumulator = DifferenceAccumulator(max_details=max_details)
    integrity = {
        "left": _verify_run_integrity(left, accumulator, "left"),
        "right": _verify_run_integrity(right, accumulator, "right"),
    }
    provenance = _compare_provenance(
        left,
        right,
        accumulator=accumulator,
        allow_source_drift=allow_source_drift,
        atol=atol,
        rtol=rtol,
    )

    for field in ("mode", "status"):
        left_value = left["manifest"].get(field)
        right_value = right["manifest"].get(field)
        if left_value != right_value:
            accumulator.fatal(
                artifact="final_manifest.json",
                path=(field,),
                category="status",
                message=f"run {field} values differ",
                left=left_value,
                right=right_value,
            )

    left_csv = set(left["csv_names"])
    right_csv = set(right["csv_names"])
    if left_csv != right_csv:
        accumulator.fatal(
            artifact="csv_artifacts",
            path=("file_set",),
            category="structure",
            message="CSV artifact sets differ between runs",
            left=sorted(left_csv),
            right=sorted(right_csv),
        )
    csv_reports: dict[str, Any] = {}
    for name in sorted(left_csv | right_csv):
        csv_reports[name] = _compare_csv_artifact(
            name,
            left,
            right,
            accumulator=accumulator,
            atol=atol,
            rtol=rtol,
        )

    before_summary = accumulator.fatal_count
    _compare_values(
        _summary_without_rows(left["summary"]),
        _summary_without_rows(right["summary"]),
        accumulator=accumulator,
        artifact="numerical_summary.json",
        path=("summary",),
        atol=atol,
        rtol=rtol,
    )
    summary_report = {
        "row_records_excluded_because_csv_is_authoritative": True,
        "fatal_differences": accumulator.fatal_count - before_summary,
    }

    left_seed_path = Path(left["dir"]) / "seed_streams.json"
    right_seed_path = Path(right["dir"]) / "seed_streams.json"
    before_seed = accumulator.fatal_count
    if left_seed_path.is_file() and right_seed_path.is_file():
        _compare_values(
            _load_json(left_seed_path),
            _load_json(right_seed_path),
            accumulator=accumulator,
            artifact="seed_streams.json",
            path=("seed_streams",),
            atol=0.0,
            rtol=0.0,
            force_exact=True,
        )
    else:
        accumulator.fatal(
            artifact="seed_streams.json",
            path=("file",),
            category="provenance",
            message="seed stream record is missing on one or both sides",
            left=left_seed_path.is_file(),
            right=right_seed_path.is_file(),
        )
    seed_report = {
        "exact_comparison": True,
        "fatal_differences": accumulator.fatal_count - before_seed,
    }

    macro_report = _compare_macros(left, right, accumulator)
    passed = accumulator.fatal_count == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "comparison_passed": passed,
        "settings": {
            "atol": atol,
            "rtol": rtol,
            "sampled_inputs_are_exact": True,
            "allow_source_drift": bool(allow_source_drift),
            "max_reported_differences_per_kind": max_details,
        },
        "left_run": _run_identity(Path(left["dir"]), left["manifest"]),
        "right_run": _run_identity(Path(right["dir"]), right["manifest"]),
        "integrity": integrity,
        "provenance": provenance,
        "csv_artifacts": csv_reports,
        "summary": summary_report,
        "seed_streams": seed_report,
        "manuscript_macros": macro_report,
        "differences": {
            "fatal_count": accumulator.fatal_count,
            "fatal_by_category": dict(sorted(accumulator.fatal_by_category.items())),
            "fatal_details": accumulator.fatal_details,
            "fatal_details_truncated": accumulator.fatal_count
            > len(accumulator.fatal_details),
            "metadata_count": accumulator.metadata_count,
            "metadata_details": accumulator.metadata_details,
            "metadata_details_truncated": accumulator.metadata_count
            > len(accumulator.metadata_details),
            "ignored_field_count": accumulator.ignored_count,
        },
    }


def _write_report(path_value: str | Path, report: Mapping[str, Any]) -> Path:
    path = Path(path_value).expanduser().resolve(strict=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ComparisonInputError(f"refusing to overwrite existing report: {path}") from exc
    except OSError as exc:
        raise ComparisonInputError(f"cannot write report {path}: {exc}") from exc
    return path


def _selftest_write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _selftest_make_run(
    root: Path,
    name: str,
    *,
    scientific_delta: float = 0.0,
    input_delta: float = 0.0,
    iteration_delta: int = 0,
    time_delta: float = 0.0,
    section_vi_hash: str = "6" * 64,
    core_hash: str = "c" * 64,
    passed: bool = True,
    macro_value: str = "1.000000e-08",
    promote: bool = False,
) -> Path:
    run_dir = root / name
    run_dir.mkdir()
    seed_streams = {
        "algorithm": "test-PCG64",
        "master_seed": 20260713,
        "streams": {"sample": {"spawn_key": [0], "state_words_uint32": [1, 2]}},
    }
    _selftest_write_json(run_dir / "seed_streams.json", seed_streams)

    csv_path = run_dir / "radial_sdp_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "experiment",
                "solver",
                "angles",
                "direction",
                "pass",
                "solver_status",
                "t_sdp",
                "radial_abs_error",
                "solver_iterations",
                "solver_solve_time",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "case_0000",
                "experiment": "radial",
                "solver": "CLARABEL",
                "angles": json.dumps([1.0, 1.1, 1.2]),
                "direction": json.dumps([0.5 + input_delta, -0.5]),
                "pass": "true" if passed else "false",
                "solver_status": "optimal" if passed else "failed",
                "t_sdp": format(2.0 + scientific_delta, ".17g"),
                "radial_abs_error": format(1.0e-8 + scientific_delta, ".17g"),
                "solver_iterations": str(12 + iteration_delta),
                "solver_solve_time": format(0.01 + time_delta, ".17g"),
            }
        )

    summary = {
        "schema_version": 1,
        "run_id": name,
        "mode": "pilot",
        "master_seed": 20260713,
        "config_hash_sha256": "a" * 64,
        "command": {
            "argv": [
                "python",
                "scripts/verify_numerics.py",
                "--run-id",
                name,
                *(["--promote"] if promote else []),
            ],
            "display": f"python scripts/verify_numerics.py --run-id {name}"
            + (" --promote" if promote else ""),
        },
        "results": {
            "artifacts": {
                "radial_sdp_results.csv": {
                    "count": 1,
                    "passed": 1 if passed else 0,
                    "failed": 0 if passed else 1,
                    "metrics": {"radial_abs_error": {"maximum": 1.0e-8 + scientific_delta}},
                }
            }
        },
        "acceptance": {"passed": passed},
        "row_records": {"radial_sdp_results.csv": [{"duplicated": "not compared"}]},
    }
    _selftest_write_json(run_dir / "numerical_summary.json", summary)
    (run_dir / "numerical_results.tex").write_text(
        "% generated\n"
        f"\\providecommand{{\\NumericalRunId}}{{{name}}}\n"
        f"\\providecommand{{\\NumericalRadialMaxAbsError}}{{{macro_value}}}\n",
        encoding="utf-8",
    )

    sources = {
        "driver": {"path": "scripts/verify_numerics.py", "bytes": 1, "sha256": "d" * 64},
        "config": {"path": "scripts/numerics_config.json", "bytes": 1, "sha256": "a" * 64},
        "core": {"path": "scripts/numerics_core.py", "bytes": 1, "sha256": core_hash},
        "optim": {"path": "scripts/numerics_optim.py", "bytes": 1, "sha256": "0" * 64},
        "io": {"path": "scripts/numerics_io.py", "bytes": 1, "sha256": "1" * 64},
        "section_vi": {"path": "sections/06.tex", "bytes": 1, "sha256": section_vi_hash},
        "section_v": {"path": "sections/05.tex", "bytes": 1, "sha256": "5" * 64},
    }
    output_names = [
        "seed_streams.json",
        "radial_sdp_results.csv",
        "numerical_summary.json",
        "numerical_results.tex",
    ]
    output_hashes = {
        artifact: {
            "bytes": (run_dir / artifact).stat().st_size,
            "sha256": _sha256_file(run_dir / artifact),
        }
        for artifact in output_names
    }
    manifest = {
        "schema_version": 1,
        "manifest_kind": "final",
        "run_id": name,
        "mode": "pilot",
        "seed": 20260713,
        "status": "pilot_complete" if passed else "pilot_failed",
        "timestamps": {"elapsed_seconds": 1.0 + time_delta},
        "config_hash_sha256": "a" * 64,
        "config": {"master_seed": 20260713},
        "source_hashes": sources,
        "output_hashes": output_hashes,
    }
    _selftest_write_json(run_dir / "final_manifest.json", manifest)
    return run_dir


def run_self_test() -> dict[str, Any]:
    """Exercise pass/fail policy using only temporary synthetic artifacts."""

    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="compare-numerical-runs-") as temporary:
        root = Path(temporary)
        baseline = _selftest_make_run(root, "baseline")
        metadata_only = _selftest_make_run(
            root, "metadata", iteration_delta=3, time_delta=2.0, promote=True
        )
        report = compare_runs(baseline, metadata_only)
        checks["iteration_and_time_do_not_fail"] = bool(
            report["comparison_passed"]
            and report["differences"]["metadata_count"] >= 1
        )

        scientific = _selftest_make_run(root, "scientific", scientific_delta=1.0e-6)
        checks["scientific_difference_fails"] = not compare_runs(
            baseline, scientific
        )["comparison_passed"]

        tiny_input = _selftest_make_run(root, "input", input_delta=1.0e-15)
        input_report = compare_runs(baseline, tiny_input, atol=1.0, rtol=1.0)
        checks["sampled_input_is_exact"] = bool(
            not input_report["comparison_passed"]
            and input_report["differences"]["fatal_by_category"].get(
                "sampled_input", 0
            )
            >= 1
        )

        presentation_drift = _selftest_make_run(
            root, "presentation", section_vi_hash="7" * 64
        )
        checks["presentation_drift_requires_flag"] = not compare_runs(
            baseline, presentation_drift
        )["comparison_passed"]
        allowed_report = compare_runs(
            baseline, presentation_drift, allow_source_drift=True
        )
        checks["presentation_drift_allowed_and_listed"] = bool(
            allowed_report["comparison_passed"]
            and allowed_report["provenance"]["source_hashes"]["allowed_differences"]
        )

        protected_drift = _selftest_make_run(
            root, "protected", core_hash="e" * 64
        )
        checks["protected_source_drift_always_fails"] = not compare_runs(
            baseline, protected_drift, allow_source_drift=True
        )["comparison_passed"]

        status_drift = _selftest_make_run(root, "status", passed=False)
        checks["pass_and_status_difference_fails"] = not compare_runs(
            baseline, status_drift
        )["comparison_passed"]

        macro_drift = _selftest_make_run(
            root, "macro", macro_value="2.000000e-08"
        )
        checks["manuscript_macro_difference_fails"] = not compare_runs(
            baseline, macro_drift
        )["comparison_passed"]

        existing = root / "existing.json"
        existing.write_text("keep", encoding="utf-8")
        try:
            _write_report(existing, {"must_not": "overwrite"})
        except ComparisonInputError:
            checks["output_refuses_overwrite"] = existing.read_text(
                encoding="utf-8"
            ) == "keep"
        else:
            checks["output_refuses_overwrite"] = False

    passed = all(checks.values())
    return {
        "self_test_passed": passed,
        "checks": checks,
        "temporary_artifacts_removed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_run", nargs="?", help="first completed raw run directory")
    parser.add_argument("right_run", nargs="?", help="second completed raw run directory")
    parser.add_argument(
        "--output", type=Path, default=None, help="write the JSON report without overwriting"
    )
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument(
        "--allow-source-drift",
        action="store_true",
        help=(
            "allow and list drift only in post-run presentation sources such as "
            "Section VI, Appendix I, Discussion, README, and main.tex"
        ),
    )
    parser.add_argument(
        "--max-differences",
        type=int,
        default=MAX_REPORTED_DIFFERENCES,
        help="maximum fatal and metadata detail records retained in the report",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run synthetic temporary-directory policy tests; no numerical samples are run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            if args.left_run is not None or args.right_run is not None:
                parser.error("run directories cannot be combined with --self-test")
            report = run_self_test()
            exit_code = 0 if report["self_test_passed"] else 1
        else:
            if args.left_run is None or args.right_run is None:
                parser.error("two completed raw run directories are required")
            report = compare_runs(
                args.left_run,
                args.right_run,
                atol=float(args.atol),
                rtol=float(args.rtol),
                allow_source_drift=bool(args.allow_source_drift),
                max_details=int(args.max_differences),
            )
            exit_code = 0 if report["comparison_passed"] else 1
        if args.output is not None:
            _write_report(args.output, report)
        print(
            json.dumps(
                report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
        )
        return exit_code
    except ComparisonInputError as exc:
        error_report = {
            "schema_version": SCHEMA_VERSION,
            "comparison_passed": False,
            "input_error": str(exc),
        }
        print(json.dumps(error_report, ensure_ascii=False, sort_keys=True, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
