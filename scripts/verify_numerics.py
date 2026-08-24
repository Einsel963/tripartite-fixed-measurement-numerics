"""Run reproducible numerical cross-checks for the current manuscript.

The driver is intentionally an orchestration layer.  Analytic transformations
and constructive states live in :mod:`numerics_core`; independent SDP and
product-state optimizers live in :mod:`numerics_optim`; immutable run
directories and promotion live in :mod:`numerics_io`.

Every invocation creates ``results/numerical_runs/<run-id>`` before tests begin.
An exception therefore still leaves start and final manifests.  Canonical
artifacts under ``data/summaries/`` are updated only by an explicitly
requested, fully validated production run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import itertools
import json
import math
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Callable, Iterable, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
from scipy.optimize import minimize_scalar

from fixed_measurement_numerics import numerics_core as core
from fixed_measurement_numerics import numerics_io as nio
from fixed_measurement_numerics import numerics_optim as optim


CONFIG_PATH = REPO_ROOT / "configs" / "numerics_config.json"
RUN_ROOT = REPO_ROOT / "results"
SUMMARY_ROOT = REPO_ROOT / "data" / "summaries"
TEX_CONTROL_SEQUENCE_PATTERN = re.compile(r"^[A-Za-z@]+$")

OUTPUT_FILES = (
    "radial_sdp_results.csv",
    "reconstruction_results.csv",
    "random_state_results.csv",
    "support_function_results.csv",
    "separability_results.csv",
    "reduction_results.csv",
    "numerical_summary.json",
    "numerical_results.tex",
)

PROMOTION_MAP = {name: name for name in OUTPUT_FILES}

COUNT_KEYS = {
    "radial_directions_per_setting",
    "secondary_solver_cases",
    "ginibre_states",
    "haar_states",
    "support_random_functionals",
    "bsp_constructions",
    "fsp_pure_states",
    "fsp_mixtures",
    "rank_one_cases",
    "rank_one_canonical_cases",
    "one_degenerate_directions_per_configuration",
    "two_degenerate_directions_per_configuration",
    "three_degenerate_directions_per_configuration",
    "conditioning_cases",
    "bsp_phase_grid",
    "fsp_multistarts",
}

TOLERANCE_KEYS = {
    "transform_abs",
    "analytic_psd",
    "analytic_trace",
    "analytic_hermiticity",
    "analytic_correlation",
    "radial_abs",
    "radial_rel",
    "solver_psd",
    "solver_trace",
    "solver_hermiticity",
    "solver_correlation",
    "secondary_solver_radial_abs",
    "quantum_support_abs",
    "product_support_gap",
    "reduction_abs",
    "decomposition_weight",
}

OPTIMIZATION_PARAMETER_KEYS = {
    "fsp_formula_grid",
    "fsp_formula_xatol",
    "fsp_formula_maxiter",
    "bsp_refinement_xatol",
    "bsp_refinement_maxiter",
    "fsp_ftol",
    "fsp_gtol",
    "fsp_maxiter",
    "fsp_maxls",
}

CONDITIONING_PARAMETER_KEYS = {
    "endpoint_distance_max",
    "endpoint_distance_min",
    "roundtrip_bound_factor",
}

SEED_STREAM_NAMES = (
    "internal_tests",
    "radial_angles",
    "radial_directions",
    "radial_secondary_selection",
    "ginibre_states",
    "ginibre_angles",
    "haar_states",
    "haar_angles",
    "support_angles",
    "support_coefficients",
    "support_fsp_starts",
    "bsp_constructions",
    "fsp_pure_states",
    "fsp_mixtures",
    "rank_one",
    "one_degenerate",
    "two_degenerate",
    "three_degenerate",
    "conditioning",
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in numerical config: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden in config: {token}")


def _require_exact_keys(mapping: Mapping[str, Any], expected: set[str], name: str) -> None:
    actual = set(mapping)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"{name} keys mismatch; missing={missing}, extra={extra}")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and strictly validate the checked-in numerical configuration."""

    with path.open("r", encoding="utf-8-sig") as handle:
        config = json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    if not isinstance(config, dict):
        raise ValueError("numerics_config.json must contain one JSON object")
    _require_exact_keys(
        config,
        {
            "schema_version",
            "master_seed",
            "angle_cutoff_rad",
            "boundary_margin_delta",
            "tiny_quadratic_negative_tolerance",
            "tolerances",
            "solvers",
            "optimization_parameters",
            "conditioning_parameters",
            "pilot",
            "production",
            "measurement_settings",
        },
        "config",
    )
    if config["schema_version"] != 1:
        raise ValueError("unsupported numerical config schema_version")
    if not isinstance(config["master_seed"], int) or isinstance(
        config["master_seed"], bool
    ):
        raise ValueError("master_seed must be an integer")
    angle_cutoff = float(config["angle_cutoff_rad"])
    margin = float(config["boundary_margin_delta"])
    tiny_negative = float(config["tiny_quadratic_negative_tolerance"])
    if not 0.0 < angle_cutoff < math.pi / 2.0:
        raise ValueError("angle_cutoff_rad must lie in (0,pi/2)")
    if not 0.0 < margin < 1.0:
        raise ValueError("boundary_margin_delta must lie in (0,1)")
    if not tiny_negative > 0.0:
        raise ValueError("tiny_quadratic_negative_tolerance must be positive")

    tolerances = config["tolerances"]
    if not isinstance(tolerances, dict):
        raise ValueError("tolerances must be an object")
    _require_exact_keys(tolerances, TOLERANCE_KEYS, "tolerances")
    for key, value in tolerances.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"tolerance {key} must be numeric")
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"tolerance {key} must be positive and finite")

    solvers = config["solvers"]
    if not isinstance(solvers, dict):
        raise ValueError("solvers must be an object")
    _require_exact_keys(solvers, {"primary", "secondary"}, "solvers")
    solver_keys = {
        "primary": {"name", "max_iter", "tol_gap_abs", "tol_gap_rel", "tol_feas"},
        "secondary": {
            "name",
            "eps_abs",
            "eps_rel",
            "max_iters",
            "normalize",
        },
    }
    for role in ("primary", "secondary"):
        solver = solvers[role]
        if not isinstance(solver, dict) or not isinstance(solver.get("name"), str):
            raise ValueError(f"solvers.{role} must contain a string name")
        _require_exact_keys(solver, solver_keys[role], f"solvers.{role}")
        for key, value in solver.items():
            if key == "name":
                continue
            if not isinstance(value, (bool, int, float)):
                raise ValueError(f"solvers.{role}.{key} has invalid type")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"solvers.{role}.{key} must be finite")
    for role, iteration_key in (("primary", "max_iter"), ("secondary", "max_iters")):
        iteration_value = solvers[role][iteration_key]
        if (
            not isinstance(iteration_value, int)
            or isinstance(iteration_value, bool)
            or iteration_value < 1
        ):
            raise ValueError(f"solvers.{role}.{iteration_key} must be positive integer")
    for role, tolerance_keys in (
        ("primary", ("tol_gap_abs", "tol_gap_rel", "tol_feas")),
        ("secondary", ("eps_abs", "eps_rel")),
    ):
        for key in tolerance_keys:
            if float(solvers[role][key]) <= 0.0:
                raise ValueError(f"solvers.{role}.{key} must be positive")
    if not isinstance(solvers["secondary"]["normalize"], bool):
        raise ValueError("solvers.secondary.normalize must be Boolean")
    if str(solvers["primary"]["name"]).upper() != "CLARABEL":
        raise ValueError("the configured primary solver must be CLARABEL")
    if str(solvers["secondary"]["name"]).upper() != "SCS":
        raise ValueError("the configured secondary solver must be SCS")

    optimization = config["optimization_parameters"]
    if not isinstance(optimization, dict):
        raise ValueError("optimization_parameters must be an object")
    _require_exact_keys(
        optimization, OPTIMIZATION_PARAMETER_KEYS, "optimization_parameters"
    )
    integer_optimization_parameters = {
        "fsp_formula_grid",
        "fsp_formula_maxiter",
        "bsp_refinement_maxiter",
        "fsp_maxiter",
        "fsp_maxls",
    }
    for key, value in optimization.items():
        if key in integer_optimization_parameters:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(
                    f"optimization_parameters.{key} must be a positive integer"
                )
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(
                f"optimization_parameters.{key} must be positive and finite"
            )
    if int(optimization["fsp_formula_grid"]) < 64:
        raise ValueError("optimization_parameters.fsp_formula_grid must be at least 64")

    conditioning = config["conditioning_parameters"]
    if not isinstance(conditioning, dict):
        raise ValueError("conditioning_parameters must be an object")
    _require_exact_keys(
        conditioning, CONDITIONING_PARAMETER_KEYS, "conditioning_parameters"
    )
    for key, value in conditioning.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(
                f"conditioning_parameters.{key} must be positive and finite"
            )
    if not float(conditioning["endpoint_distance_min"]) < float(
        conditioning["endpoint_distance_max"]
    ) < math.pi / 2.0:
        raise ValueError(
            "conditioning endpoint distances must satisfy 0 < min < max < pi/2"
        )

    for mode in ("pilot", "production"):
        counts = config[mode]
        if not isinstance(counts, dict):
            raise ValueError(f"{mode} must be an object")
        _require_exact_keys(counts, COUNT_KEYS, mode)
        for key, value in counts.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{mode}.{key} must be a positive integer")
        if counts["rank_one_canonical_cases"] > counts["rank_one_cases"]:
            raise ValueError(f"{mode} canonical rank-one count exceeds total")
        if counts["bsp_phase_grid"] < 8:
            raise ValueError(f"{mode}.bsp_phase_grid must be at least 8")
        total_radial = len(config["measurement_settings"]) * counts[
            "radial_directions_per_setting"
        ] if isinstance(config.get("measurement_settings"), list) else 0
        if total_radial and counts["secondary_solver_cases"] > total_radial:
            raise ValueError(f"{mode}.secondary_solver_cases exceeds radial cases")

    settings = config["measurement_settings"]
    if not isinstance(settings, list) or len(settings) != 4:
        raise ValueError("measurement_settings must contain exactly four entries")
    names: set[str] = set()
    random_count = 0
    for index, setting in enumerate(settings):
        if not isinstance(setting, dict):
            raise ValueError(f"measurement_settings[{index}] must be an object")
        _require_exact_keys(setting, {"name", "angles"}, f"measurement_settings[{index}]")
        name = setting["name"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("measurement setting names must be nonempty and unique")
        names.add(name)
        angles = setting["angles"]
        if angles is None:
            random_count += 1
            continue
        if not isinstance(angles, list) or len(angles) != 3:
            raise ValueError(f"measurement setting {name} needs three angles or null")
        numeric = np.asarray(angles, dtype=float)
        if not np.all(np.isfinite(numeric)) or not np.all(
            (numeric > 0.0) & (numeric < math.pi)
        ):
            raise ValueError(f"measurement setting {name} is not nondegenerate")
    if random_count != 1:
        raise ValueError("exactly one measurement setting must request random angles")
    return config


class SeedRegistry:
    """Fixed named PCG64 substreams derived from one master SeedSequence."""

    def __init__(self, master_seed: int):
        self.master_seed = int(master_seed)
        root = np.random.SeedSequence(self.master_seed)
        children = root.spawn(len(SEED_STREAM_NAMES))
        self._sequences = dict(zip(SEED_STREAM_NAMES, children))
        self._generators = {
            name: np.random.Generator(np.random.PCG64(sequence))
            for name, sequence in self._sequences.items()
        }

    def rng(self, name: str) -> np.random.Generator:
        try:
            return self._generators[name]
        except KeyError as exc:
            raise KeyError(f"unknown named random stream {name!r}") from exc

    def integer_seed(self, name: str) -> int:
        try:
            sequence = self._sequences[name]
        except KeyError as exc:
            raise KeyError(f"unknown named random stream {name!r}") from exc
        return int(sequence.generate_state(1, dtype=np.uint32)[0])

    def manifest(self) -> dict[str, Any]:
        return {
            "algorithm": "NumPy Generator(PCG64) from named SeedSequence children",
            "master_seed": self.master_seed,
            "streams": {
                name: {
                    "spawn_key": list(sequence.spawn_key),
                    "pool_size": int(sequence.pool_size),
                    "state_words_uint32": [
                        int(word)
                        for word in sequence.generate_state(4, dtype=np.uint32)
                    ],
                }
                for name, sequence in self._sequences.items()
            },
        }


class ResultStore:
    """In-memory result rows that are flushed once, including on failure."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {
            name: [] for name in OUTPUT_FILES if name.endswith(".csv")
        }

    def add(self, filename: str, row: Mapping[str, Any]) -> None:
        if filename not in self.rows:
            raise KeyError(f"unregistered CSV artifact {filename}")
        normalized = dict(row)
        # JSON forbids NaN and infinities.  Preserve any failed solver's
        # top-level non-finite diagnostic explicitly as text so the raw run
        # can still be serialized and audited instead of failing at flush.
        for key, value in list(normalized.items()):
            if (
                isinstance(value, (float, np.floating))
                and not math.isfinite(float(value))
            ):
                numeric = float(value)
                normalized[key] = (
                    "NaN"
                    if math.isnan(numeric)
                    else "+Infinity"
                    if numeric > 0.0
                    else "-Infinity"
                )
        normalized.setdefault("pass", False)
        normalized.setdefault("failure_reason", "")
        self.rows[filename].append(normalized)

    def flush(self, context: nio.RunContext) -> list[str]:
        written: list[str] = []
        for filename, rows in self.rows.items():
            leading = ["case_id", "experiment", "pass", "failure_reason"]
            keys = {str(key) for row in rows for key in row}
            fieldnames = [key for key in leading if key in keys]
            fieldnames.extend(sorted(keys - set(fieldnames)))
            if not fieldnames:
                fieldnames = leading
            context.write_csv(filename, rows, fieldnames=fieldnames)
            written.append(filename)
        return written


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _solver_options(config: Mapping[str, Any], role: str) -> tuple[str, dict[str, Any]]:
    entry = dict(config["solvers"][role])
    name = str(entry.pop("name")).upper()
    return name, entry


def _random_angles(rng: np.random.Generator, cutoff: float) -> tuple[float, float, float]:
    return tuple(float(value) for value in rng.uniform(cutoff, math.pi - cutoff, 3))


def _unit_vector(rng: np.random.Generator, size: int) -> np.ndarray:
    vector = np.asarray(rng.normal(size=size), dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RuntimeError("random generator returned the zero direction")
    return vector / norm


def _representative_coefficients() -> dict[str, np.ndarray]:
    """Return Section-IV C/M/S inputs in the manuscript A-fast order."""

    return {
        "C": np.array([1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
        "M": np.array([1.0, 0.0, 0.0, -1.0, 0.0, -1.0, -1.0, 0.0]),
        "S": np.array([1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0]),
    }


def _analytic_fsp_support(
    beta: np.ndarray,
    *,
    phase_grid: int,
    xatol: float,
    maxiter: int,
) -> dict[str, Any]:
    """Numerically maximize the public exact single-phase support objective."""

    if phase_grid < 64:
        raise ValueError("phase_grid is too small for analytic FSP support")
    phases = np.linspace(0.0, 2.0 * math.pi, phase_grid, endpoint=False)
    values = np.asarray(
        core.fsp_support_single_phase_objective(beta, phases), dtype=float
    )
    previous = np.roll(values, 1)
    following = np.roll(values, -1)
    candidates = np.flatnonzero(
        (values >= previous - 1.0e-14) & (values >= following - 1.0e-14)
    )
    if candidates.size == 0:
        candidates = np.array([int(np.argmax(values))], dtype=int)
    step = 2.0 * math.pi / phase_grid
    best_index = int(np.argmax(values))
    best_value = float(values[best_index])
    best_phase = float(phases[best_index])
    successes = 0
    failures = 0
    for index in candidates:
        center = float(phases[index])
        result = minimize_scalar(
            lambda phase: -float(
                core.fsp_support_single_phase_objective(beta, float(phase))
            ),
            method="bounded",
            bounds=(center - step, center + step),
            options={"xatol": xatol, "maxiter": maxiter},
        )
        if result.success and math.isfinite(float(result.fun)):
            successes += 1
            candidate_value = -float(result.fun)
            if candidate_value > best_value:
                best_value = candidate_value
                best_phase = float(result.x) % (2.0 * math.pi)
        else:
            failures += 1
    return {
        "value": best_value,
        "phase": best_phase,
        "phase_grid": phase_grid,
        "refinement_xatol": xatol,
        "refinement_maxiter": maxiter,
        "candidate_count": int(candidates.size),
        "successful_refinements": successes,
        "failed_refinements": failures,
    }


def _best_successful_fsp_run(
    result: optim.FSPOptimizationResult,
) -> tuple[int | None, optim.FSPStartResult | None]:
    """Select the largest finite value among converged FSP starts only."""

    successful = [
        (start_index, run)
        for start_index, run in enumerate(result.runs)
        if run.success and math.isfinite(float(run.value))
    ]
    if not successful:
        return None, None
    return max(successful, key=lambda item: float(item[1].value))


def _ulp_inward_scale(
    scale: float,
    value_function: Callable[[float], float],
    boundary: float,
    tolerance: float,
) -> tuple[float, float, int]:
    """Move a computed boundary scale inward by ULPs only when necessary."""

    candidate = float(scale)
    value = float(value_function(candidate))
    steps = 0
    while value > boundary and steps < 16:
        if value - boundary > tolerance:
            raise ArithmeticError(
                f"computed boundary exceeds target by {value - boundary:.3e}, "
                f"above tolerance {tolerance:.3e}"
            )
        candidate = float(np.nextafter(candidate, 0.0))
        value = float(value_function(candidate))
        steps += 1
    if value > boundary:
        raise ArithmeticError("failed to obtain a machine-level inward boundary scale")
    return candidate, value, steps


def _one_degenerate_reduced_budget(
    surviving_slice: np.ndarray,
    first_angle: float,
    second_angle: float,
) -> float:
    """Recompute the one-degenerate two-body budget exactly as construction does."""

    surviving = np.asarray(surviving_slice, dtype=float)
    if surviving.shape != (2, 2):
        raise ValueError("surviving_slice must have shape (2,2)")
    k_remaining = np.kron(
        core.local_K(float(second_angle)), core.local_K(float(first_angle))
    )
    omega = core.unvectorize_slice_afast(
        k_remaining @ core.vectorize_slice_afast(surviving)
    )
    return float(np.sum(np.abs(core.bipartite_Z(omega))))


def _rho_red_budget_from_gamma(
    gamma: np.ndarray,
    angles: Sequence[float],
) -> float:
    """Recompute ``R`` through the exact whitening path used by construction."""

    w = core.w_from_gamma(np.asarray(gamma, dtype=float), angles)
    return core.coherence_budget_from_w(w)


def _residual_pass(residuals: Mapping[str, float], tolerances: Mapping[str, Any]) -> bool:
    limits = {
        "hermiticity_fro": float(tolerances["analytic_hermiticity"]),
        "trace_abs": float(tolerances["analytic_trace"]),
        "psd_violation": float(tolerances["analytic_psd"]),
        "gamma_max_abs": float(tolerances["analytic_correlation"]),
        "w_max_abs": float(tolerances["analytic_correlation"]),
        "zeta_max_abs": float(tolerances["analytic_correlation"]),
        "weight_sum_abs": float(tolerances["decomposition_weight"]),
        "modulus_decomposition_max_abs": float(tolerances["decomposition_weight"]),
        "consistency_max_abs": float(tolerances["reduction_abs"]),
    }
    for key, limit in limits.items():
        if key in residuals:
            value = float(residuals[key])
            if not math.isfinite(value) or value > limit:
                return False
    return True


def _case_failure(base: Mapping[str, Any], exc: BaseException) -> dict[str, Any]:
    return {
        **dict(base),
        "pass": False,
        "failure_reason": f"{type(exc).__name__}: {exc}",
    }


def _radial_solver_failures(
    result: optim.RadialSDPResult,
    t_analytic: float,
    tolerances: Mapping[str, Any],
) -> tuple[list[str], float, float]:
    """Validate one SDP result using independently recomputed diagnostics."""

    failures: list[str] = []
    if result.status not in {"optimal", "optimal_inaccurate"}:
        failures.append(f"solver_status={result.status}")
    t_sdp = float(result.t_value) if result.t_value is not None else math.nan
    radial_abs_error = abs(t_sdp - float(t_analytic))
    radial_rel_error = radial_abs_error / max(abs(float(t_analytic)), 1.0e-300)
    if not math.isfinite(t_sdp):
        failures.append("solver returned a non-finite radial value")
    if not math.isfinite(radial_abs_error) or radial_abs_error > float(
        tolerances["radial_abs"]
    ):
        failures.append("radial analytic/SDP absolute error exceeds tolerance")
    if not math.isfinite(radial_rel_error) or radial_rel_error > float(
        tolerances["radial_rel"]
    ):
        failures.append("radial analytic/SDP relative error exceeds tolerance")
    diagnostics = {
        "psd_violation": (result.psd_violation, "solver_psd"),
        "trace_residual": (result.trace_residual, "solver_trace"),
        "hermiticity_residual": (
            result.hermiticity_residual,
            "solver_hermiticity",
        ),
        "correlation_residual": (
            result.correlation_residual,
            "solver_correlation",
        ),
        "correlation_imaginary_residual": (
            result.correlation_imaginary_residual,
            "solver_correlation",
        ),
    }
    for field, (value, tolerance_key) in diagnostics.items():
        limit = float(tolerances[tolerance_key])
        if value is None or not math.isfinite(float(value)) or float(value) > limit:
            failures.append(f"solver {field}={value} exceeds {limit:.3e}")
    return failures, radial_abs_error, radial_rel_error


# Experiment functions are defined below.  Each catches per-case failures and
# appends them to the relevant CSV; only the internal consistency gate raises
# immediately.


def _run_all_experiments(
    config: Mapping[str, Any],
    mode: str,
    seeds: SeedRegistry,
    store: ResultStore,
) -> dict[str, Any]:
    internal_seed = seeds.integer_seed("internal_tests")
    internal_tests = core.run_internal_tests(
        seed=internal_seed,
        tolerance=float(config["tolerances"]["transform_abs"]),
    )
    mode_config = config[mode]
    metadata: dict[str, Any] = {
        "internal_tests": _plain(internal_tests),
        "mode_counts": dict(mode_config),
        "optimization_parameters": dict(config["optimization_parameters"]),
        "conditioning_parameters": dict(config["conditioning_parameters"]),
        "solver_parameters": {
            "primary": dict(config["solvers"]["primary"]),
            "secondary": dict(config["solvers"]["secondary"]),
        },
    }
    _run_radial_experiment(config, mode_config, seeds, store)
    _run_random_state_experiment(config, mode_config, seeds, store)
    _run_support_experiment(config, mode_config, seeds, store)
    _run_separability_experiment(config, mode_config, seeds, store)
    _run_rank_one_experiment(config, mode_config, seeds, store)
    _run_degenerate_experiments(config, mode_config, seeds, store)
    _run_conditioning_experiment(config, mode_config, seeds, store)
    return metadata


def _run_radial_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    tolerances = config["tolerances"]
    margin = float(config["boundary_margin_delta"])
    cutoff = float(config["angle_cutoff_rad"])
    primary_name, primary_options = _solver_options(config, "primary")
    secondary_name, secondary_options = _solver_options(config, "secondary")
    direction_rng = seeds.rng("radial_directions")
    angle_rng = seeds.rng("radial_angles")
    per_setting = int(counts["radial_directions_per_setting"])

    cases: list[dict[str, Any]] = []
    for setting in config["measurement_settings"]:
        for setting_index in range(per_setting):
            angles = (
                _random_angles(angle_rng, cutoff)
                if setting["angles"] is None
                else tuple(float(value) for value in setting["angles"])
            )
            cases.append(
                {
                    "case_id": f"radial_{setting['name']}_{setting_index:04d}",
                    "setting": str(setting["name"]),
                    "setting_index": setting_index,
                    "angles": angles,
                    "direction": _unit_vector(direction_rng, 8),
                }
            )

    secondary_count = min(int(counts["secondary_solver_cases"]), len(cases))
    secondary_rng = seeds.rng("radial_secondary_selection")
    secondary_indices = set(
        int(index)
        for index in secondary_rng.choice(
            len(cases), size=secondary_count, replace=False
        )
    )

    for case_index, case in enumerate(cases):
        case_id = str(case["case_id"])
        base = {
            "case_id": case_id,
            "experiment": "nondegenerate_radial",
            "setting": case["setting"],
            "setting_index": case["setting_index"],
            "angles": case["angles"],
            "direction": case["direction"],
        }
        try:
            direction = np.asarray(case["direction"], dtype=float)
            angles = tuple(float(value) for value in case["angles"])
            direction_norm = float(np.linalg.norm(direction))
            quadratic = core.quadratic_sector_values_from_gamma(direction, angles)
            minimum_quadratic = float(np.min(quadratic))
            negative_tolerance = float(config["tiny_quadratic_negative_tolerance"])
            if minimum_quadratic < -negative_tolerance:
                raise ArithmeticError(
                    "materially negative pulled-back quadratic value: "
                    f"{minimum_quadratic:.3e}"
                )
            budget_direction = core.coherence_budget_from_gamma(direction, angles)
            if budget_direction <= 0.0:
                raise ArithmeticError("nonzero direction has vanishing coherence budget")
            t_analytic = 4.0 / budget_direction
            gamma_inside = (1.0 - margin) * t_analytic * direction
            gamma_boundary = t_analytic * direction
            gamma_outside = (1.0 + margin) * t_analytic * direction
            budget_inside = core.coherence_budget_from_gamma(gamma_inside, angles)
            budget_boundary = core.coherence_budget_from_gamma(gamma_boundary, angles)
            budget_outside = core.coherence_budget_from_gamma(gamma_outside, angles)
            classification_pass = (
                budget_inside < 4.0
                and abs(budget_boundary - 4.0)
                <= 10.0 * float(tolerances["transform_abs"])
                and budget_outside > 4.0
            )
        except Exception as exc:
            for solver_name in (
                [primary_name, secondary_name]
                if case_index in secondary_indices
                else [primary_name]
            ):
                store.add(
                    "radial_sdp_results.csv",
                    _case_failure({**base, "solver": solver_name}, exc),
                )
            for region in ("interior", "boundary", "solver_mixture_interior"):
                store.add(
                    "reconstruction_results.csv",
                    _case_failure(
                        {
                            **base,
                            "case_id": f"{case_id}_{region}",
                            "region": region,
                            "experiment": "constructive_realization",
                        },
                        exc,
                    ),
                )
            continue

        primary_result: optim.RadialSDPResult | None = None
        solver_specs = [(primary_name, primary_options, False)]
        if case_index in secondary_indices:
            solver_specs.append((secondary_name, secondary_options, True))
        for solver_name, solver_options, is_secondary in solver_specs:
            try:
                result = optim.solve_radial_sdp(
                    direction,
                    angles=angles,
                    solver=solver_name,
                    solver_options=solver_options,
                )
                if not is_secondary:
                    primary_result = result
                radial_abs_error = (
                    abs(float(result.t_value) - t_analytic)
                    if result.t_value is not None
                    else math.inf
                )
                radial_rel_error = radial_abs_error / max(abs(t_analytic), 1.0e-300)
                failures: list[str] = []
                if result.status not in {"optimal", "optimal_inaccurate"}:
                    failures.append(f"solver_status={result.status}")
                if result.t_value is None or not math.isfinite(
                    float(result.t_value)
                ):
                    failures.append("solver returned a non-finite radial value")
                radial_limit = float(
                    tolerances[
                        "secondary_solver_radial_abs" if is_secondary else "radial_abs"
                    ]
                )
                if not math.isfinite(radial_abs_error) or radial_abs_error > radial_limit:
                    failures.append(
                        f"radial_abs_error={radial_abs_error:.3e}>{radial_limit:.3e}"
                    )
                if not is_secondary and (
                    not math.isfinite(radial_rel_error)
                    or radial_rel_error > float(tolerances["radial_rel"])
                ):
                    failures.append(
                        f"radial_rel_error={radial_rel_error:.3e}>"
                        f"{float(tolerances['radial_rel']):.3e}"
                    )
                diagnostic_limits = {
                    "psd_violation": float(tolerances["solver_psd"]),
                    "trace_residual": float(tolerances["solver_trace"]),
                    "hermiticity_residual": float(tolerances["solver_hermiticity"]),
                    "correlation_residual": float(tolerances["solver_correlation"]),
                    "correlation_imaginary_residual": float(
                        tolerances["solver_correlation"]
                    ),
                }
                for field, limit in diagnostic_limits.items():
                    value = getattr(result, field)
                    if value is None or not math.isfinite(float(value)) or float(value) > limit:
                        failures.append(f"{field}={value}>{limit:.3e}")
                if not classification_pass:
                    failures.append("interior/boundary/exterior analytic classification failed")
                store.add(
                    "radial_sdp_results.csv",
                    {
                        **base,
                        "solver": solver_name,
                        "secondary_crosscheck": is_secondary,
                        "solver_status": result.status,
                        "solver_iterations": result.iterations,
                        "solver_solve_time": result.solve_time,
                        "solver_setup_time": result.setup_time,
                        "solver_objective": result.objective,
                        "solver_options": result.solver_options,
                        "direction_norm": direction_norm,
                        "minimum_quadratic": minimum_quadratic,
                        "budget_direction": budget_direction,
                        "t_analytic": t_analytic,
                        "t_sdp": result.t_value,
                        "radial_abs_error": radial_abs_error,
                        "radial_rel_error": radial_rel_error,
                        "trace_residual": result.trace_residual,
                        "hermiticity_residual": result.hermiticity_residual,
                        "minimum_eigenvalue": result.minimum_eigenvalue,
                        "psd_violation": result.psd_violation,
                        "correlation_residual": result.correlation_residual,
                        "correlation_imaginary_residual": result.correlation_imaginary_residual,
                        "maximum_primal_residual": result.maximum_primal_residual,
                        "budget_inside": budget_inside,
                        "budget_boundary": budget_boundary,
                        "budget_outside": budget_outside,
                        "classification_margin": margin,
                        "pass": not failures,
                        "failure_reason": "; ".join(failures),
                    },
                )
            except Exception as exc:
                store.add(
                    "radial_sdp_results.csv",
                    _case_failure({**base, "solver": solver_name}, exc),
                )

        # Constructive interior state at the declared analytic interior point.
        interior_base = {
            **base,
            "case_id": f"{case_id}_interior",
            "experiment": "constructive_realization",
            "region": "interior",
            "target_scale": (1.0 - margin) * t_analytic,
            "target_budget": budget_inside,
        }
        try:
            construction = core.construct_rho_red_from_gamma(
                gamma_inside,
                angles,
                budget_tolerance=float(
                    config["tiny_quadratic_negative_tolerance"]
                ),
            )
            residuals = core.rho_red_residuals(construction, gamma_inside, angles)
            correlation_residual = float(residuals.get("gamma_max_abs", math.inf))
            passed = _residual_pass(residuals, tolerances)
            store.add(
                "reconstruction_results.csv",
                {
                    **interior_base,
                    **residuals,
                    "correlation_residual": correlation_residual,
                    "construction_budget": construction.budget,
                    "minimum_sector_slack": float(np.min(construction.delta)),
                    "pass": passed,
                    "failure_reason": "" if passed else "analytic residual exceeds tolerance",
                },
            )
        except Exception as exc:
            store.add(
                "reconstruction_results.csv", _case_failure(interior_base, exc)
            )

        # The exact boundary scale is retained for the SDP comparison.  The
        # constructive state alone may move inward by one or more ULPs, with
        # the actual budget and adjustment recorded explicitly.
        boundary_base = {
            **base,
            "case_id": f"{case_id}_boundary",
            "experiment": "constructive_realization",
            "region": "boundary",
            "analytic_boundary_scale": t_analytic,
        }
        try:
            unadjusted_construction_budget = _rho_red_budget_from_gamma(
                t_analytic * direction, angles
            )
            construction_scale, construction_budget, ulp_steps = _ulp_inward_scale(
                t_analytic,
                lambda scale: _rho_red_budget_from_gamma(
                    scale * direction, angles
                ),
                4.0,
                float(config["tiny_quadratic_negative_tolerance"]),
            )
            construction_gamma = construction_scale * direction
            construction = core.construct_rho_red_from_gamma(
                construction_gamma,
                angles,
                budget_tolerance=float(
                    config["tiny_quadratic_negative_tolerance"]
                ),
            )
            residuals = core.rho_red_residuals(
                construction, construction_gamma, angles
            )
            correlation_residual = float(residuals.get("gamma_max_abs", math.inf))
            passed = _residual_pass(residuals, tolerances)
            store.add(
                "reconstruction_results.csv",
                {
                    **boundary_base,
                    **residuals,
                    "target_scale": construction_scale,
                    "target_budget": construction_budget,
                    "unadjusted_construction_budget": unadjusted_construction_budget,
                    "analytic_boundary_budget": budget_boundary,
                    "boundary_scale_abs_adjustment": abs(t_analytic - construction_scale),
                    "boundary_budget_gap": 4.0 - construction_budget,
                    "boundary_ulp_steps": ulp_steps,
                    "correlation_residual": correlation_residual,
                    "construction_budget": construction.budget,
                    "minimum_sector_slack": float(np.min(construction.delta)),
                    "pass": passed,
                    "failure_reason": "" if passed else "analytic residual exceeds tolerance",
                },
            )
        except Exception as exc:
            store.add(
                "reconstruction_results.csv", _case_failure(boundary_base, exc)
            )

        mixture_base = {
            **base,
            "case_id": f"{case_id}_solver_mixture_interior",
            "experiment": "constructive_realization",
            "region": "solver_mixture_interior",
        }
        try:
            if primary_result is None or primary_result.rho is None or primary_result.t_value is None:
                raise RuntimeError("primary solver returned no boundary density matrix")
            mixed = (1.0 - margin) * primary_result.rho + margin * np.eye(8) / 8.0
            mixed_target = (1.0 - margin) * float(primary_result.t_value) * direction
            density_residuals = core.density_residuals(mixed)
            direct = core.correlations_from_state(
                mixed, core.measurement_setting(angles)
            )
            correlation_residual = float(np.max(np.abs(direct - mixed_target)))
            solver_pass = (
                density_residuals["psd_violation"] <= float(tolerances["solver_psd"])
                and density_residuals["trace_abs"] <= float(tolerances["solver_trace"])
                and density_residuals["hermiticity_fro"]
                <= float(tolerances["solver_hermiticity"])
                and correlation_residual <= float(tolerances["solver_correlation"])
            )
            store.add(
                "reconstruction_results.csv",
                {
                    **mixture_base,
                    **density_residuals,
                    "source_solver_status": primary_result.status,
                    "target_scale": (1.0 - margin) * float(primary_result.t_value),
                    "target_budget": core.coherence_budget_from_gamma(mixed_target, angles),
                    "correlation_residual": correlation_residual,
                    "pass": solver_pass,
                    "failure_reason": "" if solver_pass else "solver mixture residual exceeds tolerance",
                },
            )
        except Exception as exc:
            store.add(
                "reconstruction_results.csv", _case_failure(mixture_base, exc)
            )


def _run_random_state_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    tolerances = config["tolerances"]
    cutoff = float(config["angle_cutoff_rad"])
    solver_name, solver_options = _solver_options(config, "primary")
    specifications = (
        (
            "ginibre_hilbert_schmidt",
            int(counts["ginibre_states"]),
            seeds.rng("ginibre_states"),
            seeds.rng("ginibre_angles"),
            core.ginibre_hilbert_schmidt_density,
        ),
        (
            "haar_pure",
            int(counts["haar_states"]),
            seeds.rng("haar_states"),
            seeds.rng("haar_angles"),
            core.haar_pure_density,
        ),
    )
    for ensemble, count, state_rng, angle_rng, sampler in specifications:
        for index in range(count):
            base = {
                "case_id": f"random_{ensemble}_{index:04d}",
                "experiment": "random_physical_state_sanity",
                "ensemble": ensemble,
                "ensemble_index": index,
            }
            try:
                rho = sampler(state_rng, dimension=8)
                angles = _random_angles(angle_rng, cutoff)
                measurements = core.measurement_setting(angles)
                gamma = core.correlations_from_state(rho, measurements)
                gamma_norm = float(np.linalg.norm(gamma))
                if gamma_norm <= 1.0e-14:
                    raise ArithmeticError("random state produced a numerically zero gamma vector")
                direction = gamma / gamma_norm
                budget = core.coherence_budget_from_gamma(gamma, angles)
                budget_direction = core.coherence_budget_from_gamma(direction, angles)
                t_analytic = 4.0 / budget_direction
                radial = optim.solve_radial_sdp(
                    direction,
                    angles=angles,
                    solver=solver_name,
                    solver_options=solver_options,
                )
                t_sdp = float(radial.t_value) if radial.t_value is not None else math.nan
                radial_abs_error = abs(t_sdp - t_analytic)
                radial_rel_error = radial_abs_error / max(abs(t_analytic), 1.0e-300)
                density = core.density_residuals(rho)
                failures: list[str] = []
                if budget > 4.0 + float(tolerances["transform_abs"]):
                    failures.append(f"physical-state budget R={budget:.6e}>4")
                if not _residual_pass(density, tolerances):
                    failures.append("sampled density residual exceeds analytic tolerance")
                if radial.status not in {"optimal", "optimal_inaccurate"}:
                    failures.append(f"solver_status={radial.status}")
                if not math.isfinite(t_sdp):
                    failures.append("solver returned a non-finite radial value")
                if radial_abs_error > float(tolerances["radial_abs"]):
                    failures.append("radial analytic/SDP error exceeds tolerance")
                if radial_rel_error > float(tolerances["radial_rel"]):
                    failures.append("radial analytic/SDP relative error exceeds tolerance")
                if t_sdp - gamma_norm < -float(tolerances["radial_abs"]):
                    failures.append("sampled physical point lies beyond numerical radial boundary")
                for field, limit_key in (
                    ("psd_violation", "solver_psd"),
                    ("trace_residual", "solver_trace"),
                    ("hermiticity_residual", "solver_hermiticity"),
                    ("correlation_residual", "solver_correlation"),
                    (
                        "correlation_imaginary_residual",
                        "solver_correlation",
                    ),
                ):
                    value = getattr(radial, field)
                    limit = float(tolerances[limit_key])
                    if (
                        value is None
                        or not math.isfinite(float(value))
                        or float(value) > limit
                    ):
                        failures.append(f"solver {field} exceeds tolerance")
                store.add(
                    "random_state_results.csv",
                    {
                        **base,
                        "angles": angles,
                        "gamma": gamma,
                        "gamma_norm": gamma_norm,
                        "purity": float(np.trace(rho @ rho).real),
                        "coherence_budget": budget,
                        "radial_feasibility_margin": 4.0 - budget,
                        "t_analytic": t_analytic,
                        "t_sdp": radial.t_value,
                        "state_to_sdp_margin": t_sdp - gamma_norm,
                        "radial_abs_error": radial_abs_error,
                        "radial_rel_error": radial_rel_error,
                        "solver": solver_name,
                        "solver_status": radial.status,
                        "solver_iterations": radial.iterations,
                        "solver_solve_time": radial.solve_time,
                        "solver_setup_time": radial.setup_time,
                        "solver_objective": radial.objective,
                        "solver_psd_violation": radial.psd_violation,
                        "solver_trace_residual": radial.trace_residual,
                        "solver_hermiticity_residual": radial.hermiticity_residual,
                        "solver_correlation_residual": radial.correlation_residual,
                        "solver_correlation_imaginary_residual": radial.correlation_imaginary_residual,
                        "solver_maximum_primal_residual": radial.maximum_primal_residual,
                        **density,
                        "pass": not failures,
                        "failure_reason": "; ".join(failures),
                    },
                )
            except Exception as exc:
                store.add("random_state_results.csv", _case_failure(base, exc))


def _run_support_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    tolerances = config["tolerances"]
    cutoff = float(config["angle_cutoff_rad"])
    angle_rng = seeds.rng("support_angles")
    coefficient_rng = seeds.rng("support_coefficients")
    fsp_rng = seeds.rng("support_fsp_starts")
    bsp_grid = int(counts["bsp_phase_grid"])
    fsp_starts = int(counts["fsp_multistarts"])
    optimization_parameters = config["optimization_parameters"]
    fsp_formula_grid = int(optimization_parameters["fsp_formula_grid"])
    fsp_formula_xatol = float(optimization_parameters["fsp_formula_xatol"])
    fsp_formula_maxiter = int(optimization_parameters["fsp_formula_maxiter"])
    bsp_refinement_xatol = float(
        optimization_parameters["bsp_refinement_xatol"]
    )
    bsp_refinement_maxiter = int(
        optimization_parameters["bsp_refinement_maxiter"]
    )
    fsp_ftol = float(optimization_parameters["fsp_ftol"])
    fsp_gtol = float(optimization_parameters["fsp_gtol"])
    fsp_maxiter = int(optimization_parameters["fsp_maxiter"])
    fsp_maxls = int(optimization_parameters["fsp_maxls"])

    representative_settings: list[tuple[str, tuple[float, float, float]]] = []
    for setting in config["measurement_settings"]:
        angles = (
            _random_angles(angle_rng, cutoff)
            if setting["angles"] is None
            else tuple(float(value) for value in setting["angles"])
        )
        representative_settings.append((str(setting["name"]), angles))

    cases: list[dict[str, Any]] = []
    for setting_name, angles in representative_settings:
        for functional_name, coefficients in _representative_coefficients().items():
            cases.append(
                {
                    "case_id": f"support_{setting_name}_{functional_name}",
                    "case_kind": "representative",
                    "functional": functional_name,
                    "setting": setting_name,
                    "angles": angles,
                    "coefficients": coefficients,
                }
            )
    for index in range(int(counts["support_random_functionals"])):
        cases.append(
            {
                "case_id": f"support_random_{index:04d}",
                "case_kind": "random_real_coefficients",
                "functional": "random",
                "setting": "random_nondegenerate",
                "angles": _random_angles(angle_rng, cutoff),
                "coefficients": _unit_vector(coefficient_rng, 8),
            }
        )

    for case in cases:
        base = {
            "case_id": case["case_id"],
            "experiment": "bell_support",
            "case_kind": case["case_kind"],
            "functional": case["functional"],
            "setting": case["setting"],
            "angles": case["angles"],
            "coefficients": case["coefficients"],
        }
        try:
            coefficients = np.asarray(case["coefficients"], dtype=float)
            angles = tuple(float(value) for value in case["angles"])
            measurements = core.measurement_setting(angles)
            beta = core.bell_sector_responses(coefficients, angles)
            h_q_analytic = core.quantum_support_from_beta(beta)
            h_bsp_analytic = core.bsp_support_from_beta(beta)
            fixed_cut_analytic = core.fixed_partition_supports_from_beta(beta)
            fsp_formula = _analytic_fsp_support(
                beta,
                phase_grid=fsp_formula_grid,
                xatol=fsp_formula_xatol,
                maxiter=fsp_formula_maxiter,
            )
            h_fsp_analytic = float(fsp_formula["value"])

            operator = core.bell_operator(coefficients, measurements)
            operator_independent = optim.bell_operator(
                coefficients, measurements=measurements
            )
            operator_abs_error = float(
                np.max(np.abs(operator - operator_independent))
            )
            h_q_numeric = optim.quantum_support(operator)
            bsp_numeric = optim.optimize_bsp_product_states(
                operator,
                measurements,
                grid_size=bsp_grid,
                refine=True,
                refinement_xatol=bsp_refinement_xatol,
                refinement_maxiter=bsp_refinement_maxiter,
            )
            fsp_numeric = optim.optimize_fsp_product_states(
                operator,
                measurements,
                starts=fsp_starts,
                rng=fsp_rng,
                ftol=fsp_ftol,
                gtol=fsp_gtol,
                maxiter=fsp_maxiter,
                maxls=fsp_maxls,
            )

            raw_best_fsp_index = int(fsp_numeric.best_start_index)
            raw_best_fsp_run = fsp_numeric.runs[raw_best_fsp_index]
            best_successful_fsp_index, best_successful_fsp_run = (
                _best_successful_fsp_run(fsp_numeric)
            )
            if best_successful_fsp_run is not None:
                h_fsp_numeric_lower: float | None = float(
                    best_successful_fsp_run.value
                )
            else:
                h_fsp_numeric_lower = None

            quantum_abs_error = abs(h_q_numeric - h_q_analytic)
            quantum_rel_error = quantum_abs_error / max(abs(h_q_analytic), 1.0e-300)
            bsp_gap = h_bsp_analytic - bsp_numeric.value
            fsp_gap = (
                h_fsp_analytic - h_fsp_numeric_lower
                if h_fsp_numeric_lower is not None
                else None
            )
            bsp_abs_error = abs(bsp_gap)
            fsp_abs_error = abs(fsp_gap) if fsp_gap is not None else None
            numeric_cuts = {cut.cut: cut.value for cut in bsp_numeric.cuts}
            cut_gaps = {
                cut: fixed_cut_analytic[cut] - numeric_cuts[cut]
                for cut in fixed_cut_analytic
            }
            maximum_cut_abs_error = max(abs(value) for value in cut_gaps.values())
            bsp_refinement_failures = sum(
                cut.failed_refinements for cut in bsp_numeric.cuts
            )
            failures: list[str] = []
            quantum_limit = float(tolerances["quantum_support_abs"])
            product_limit = float(tolerances["product_support_gap"])
            if operator_abs_error > quantum_limit:
                failures.append("independent Bell-operator construction mismatch")
            if quantum_abs_error > quantum_limit:
                failures.append("quantum support mismatch")
            if bsp_abs_error > product_limit:
                failures.append("BSP numerical lower bound did not reach analytic support")
            if fsp_abs_error is None:
                failures.append("FSP multistart produced no successful finite run")
            elif fsp_abs_error > product_limit:
                failures.append("FSP multistart did not reach analytic support")
            if maximum_cut_abs_error > product_limit:
                failures.append("one or more fixed-cut BSP optimizations missed support")
            if bsp_refinement_failures:
                failures.append(f"BSP refinement failures={bsp_refinement_failures}")
            if fsp_formula["failed_refinements"]:
                failures.append(
                    f"analytic FSP refinement failures={fsp_formula['failed_refinements']}"
                )
            store.add(
                "support_function_results.csv",
                {
                    **base,
                    "beta": beta,
                    "operator_abs_error": operator_abs_error,
                    "h_q_analytic": h_q_analytic,
                    "h_q_numeric": h_q_numeric,
                    "quantum_abs_error": quantum_abs_error,
                    "quantum_rel_error": quantum_rel_error,
                    "h_bsp_analytic": h_bsp_analytic,
                    "h_bsp_numeric_lower": bsp_numeric.value,
                    "bsp_gap": bsp_gap,
                    "bsp_abs_error": bsp_abs_error,
                    "bsp_winning_cut": bsp_numeric.winning_cut,
                    "bsp_grid_size": bsp_grid,
                    "bsp_refinement_xatol": bsp_refinement_xatol,
                    "bsp_refinement_maxiter": bsp_refinement_maxiter,
                    "bsp_cut_analytic": fixed_cut_analytic,
                    "bsp_cut_numeric": numeric_cuts,
                    "bsp_cut_gaps": cut_gaps,
                    "bsp_maximum_cut_abs_error": maximum_cut_abs_error,
                    "bsp_refinement_failures": bsp_refinement_failures,
                    "bsp_cut_results": _plain(bsp_numeric.cuts),
                    "h_fsp_analytic": h_fsp_analytic,
                    "h_fsp_numeric_lower": h_fsp_numeric_lower,
                    "h_fsp_raw_best_observed": fsp_numeric.value,
                    "fsp_gap": fsp_gap,
                    "fsp_abs_error": fsp_abs_error,
                    "fsp_formula_phase": fsp_formula["phase"],
                    "fsp_formula_phase_grid": fsp_formula["phase_grid"],
                    "fsp_formula_refinement_xatol": fsp_formula[
                        "refinement_xatol"
                    ],
                    "fsp_formula_refinement_maxiter": fsp_formula[
                        "refinement_maxiter"
                    ],
                    "fsp_formula_candidate_count": fsp_formula["candidate_count"],
                    "fsp_formula_refinement_failures": fsp_formula[
                        "failed_refinements"
                    ],
                    "fsp_multistarts": fsp_starts,
                    "fsp_ftol": fsp_ftol,
                    "fsp_gtol": fsp_gtol,
                    "fsp_maxiter": fsp_maxiter,
                    "fsp_maxls": fsp_maxls,
                    "fsp_successful_starts": fsp_numeric.successful_starts,
                    "fsp_failed_starts": fsp_numeric.failed_starts,
                    "fsp_raw_best_start_index": raw_best_fsp_index,
                    "fsp_raw_best_start_success": raw_best_fsp_run.success,
                    "fsp_raw_best_status": raw_best_fsp_run.status,
                    "fsp_raw_best_message": raw_best_fsp_run.message,
                    "fsp_raw_best_value": raw_best_fsp_run.value,
                    "fsp_raw_best_gradient_norm": raw_best_fsp_run.gradient_norm,
                    "fsp_raw_best_phases": raw_best_fsp_run.phases,
                    "fsp_best_successful_start_index": best_successful_fsp_index,
                    "fsp_best_start_success": best_successful_fsp_run is not None,
                    "fsp_best_status": (
                        best_successful_fsp_run.status
                        if best_successful_fsp_run is not None
                        else None
                    ),
                    "fsp_best_message": (
                        best_successful_fsp_run.message
                        if best_successful_fsp_run is not None
                        else "no successful finite start"
                    ),
                    "fsp_best_gradient_norm": (
                        best_successful_fsp_run.gradient_norm
                        if best_successful_fsp_run is not None
                        else None
                    ),
                    "fsp_best_phases": (
                        best_successful_fsp_run.phases
                        if best_successful_fsp_run is not None
                        else None
                    ),
                    "fsp_start_statuses": [
                        {
                            "start_index": start_index,
                            "success": run.success,
                            "status": run.status,
                            "message": run.message,
                            "value": run.value,
                            "gradient_norm": run.gradient_norm,
                        }
                        for start_index, run in enumerate(fsp_numeric.runs)
                    ],
                    "fsp_runs": _plain(fsp_numeric.runs),
                    "pass": not failures,
                    "failure_reason": "; ".join(failures),
                },
            )
        except Exception as exc:
            store.add("support_function_results.csv", _case_failure(base, exc))


def _run_separability_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    tolerances = config["tolerances"]
    cutoff = float(config["angle_cutoff_rad"])

    bsp_rng = seeds.rng("bsp_constructions")
    for index in range(int(counts["bsp_constructions"])):
        tight = index == 0
        base = {
            "case_id": f"separability_bsp_{index:04d}",
            "experiment": "bsp_constructive_sanity",
            "separability_class": "BSP",
            "tight_sample": tight,
        }
        try:
            if tight:
                phases = bsp_rng.uniform(0.0, 2.0 * math.pi, 2)
                target_zeta = np.array(
                    [
                        2.0 * np.exp(1.0j * phases[0]),
                        2.0 * np.exp(1.0j * phases[1]),
                        0.0j,
                        0.0j,
                    ],
                    dtype=complex,
                )
            else:
                raw = bsp_rng.normal(size=4) + 1.0j * bsp_rng.normal(size=4)
                radii = np.abs(raw)
                cap = min(2.0 / float(np.max(radii)), 4.0 / float(np.sum(radii)))
                fraction = float(bsp_rng.uniform(0.15, 0.95))
                target_zeta = fraction * cap * raw
            decomposition = core.construct_bsp_decomposition(
                target_zeta,
                residual_tolerance=float(tolerances["decomposition_weight"]),
                weight_tolerance=float(tolerances["decomposition_weight"]),
            )
            angles = _random_angles(bsp_rng, cutoff)
            target_w = core.w_from_zeta(target_zeta)
            target_gamma = core.gamma_from_w(target_w, angles)
            direct_gamma = core.correlations_from_state(
                decomposition.rho, core.measurement_setting(angles)
            )
            gamma_residual = float(np.max(np.abs(direct_gamma - target_gamma)))
            residuals = dict(decomposition.residuals)
            residuals["gamma_max_abs"] = gamma_residual
            component_diagnostics: list[dict[str, Any]] = []
            for component_index, component in enumerate(decomposition.components):
                density = core.density_residuals(component.rho)
                component_diagnostics.append(
                    {
                        "component_index": component_index,
                        "partition": component.partition,
                        "weight": component.weight,
                        "parent_vertex_index": component.parent_vertex_index,
                        "parent_support": component.parent_support,
                        "sector_pair": component.sector_pair,
                        "sector_phases": component.sector_phases,
                        **density,
                    }
                )
            minimum_weight = float(
                min(component.weight for component in decomposition.components)
            )
            maximum_component_hermiticity = max(
                float(item["hermiticity_fro"]) for item in component_diagnostics
            )
            maximum_component_trace_abs = max(
                float(item["trace_abs"]) for item in component_diagnostics
            )
            maximum_component_psd_violation = max(
                float(item["psd_violation"]) for item in component_diagnostics
            )
            minimum_component_eigenvalue = min(
                float(item["min_eigenvalue"]) for item in component_diagnostics
            )
            radii = np.abs(target_zeta)
            r_max = float(np.max(radii))
            budget = float(np.sum(radii))
            passed = (
                _residual_pass(residuals, tolerances)
                and r_max <= 2.0 + float(tolerances["decomposition_weight"])
                and budget <= 4.0 + float(tolerances["decomposition_weight"])
                and minimum_weight >= -float(tolerances["decomposition_weight"])
                and maximum_component_hermiticity
                <= float(tolerances["analytic_hermiticity"])
                and maximum_component_trace_abs
                <= float(tolerances["analytic_trace"])
                and maximum_component_psd_violation
                <= float(tolerances["analytic_psd"])
            )
            store.add(
                "separability_results.csv",
                {
                    **base,
                    "angles": angles,
                    "target_zeta": target_zeta,
                    "sector_radii": radii,
                    "r_max": r_max,
                    "coherence_budget": budget,
                    "component_count": len(decomposition.components),
                    "minimum_component_weight": minimum_weight,
                    "maximum_component_hermiticity_residual": maximum_component_hermiticity,
                    "maximum_component_trace_abs": maximum_component_trace_abs,
                    "maximum_component_psd_violation": maximum_component_psd_violation,
                    "minimum_component_eigenvalue": minimum_component_eigenvalue,
                    "component_diagnostics": component_diagnostics,
                    "vertex_weights": decomposition.vertex_weights,
                    **residuals,
                    "correlation_residual": gamma_residual,
                    "pass": passed,
                    "failure_reason": "" if passed else "BSP construction residual or weight exceeded tolerance",
                },
            )
        except Exception as exc:
            store.add("separability_results.csv", _case_failure(base, exc))

    pure_rng = seeds.rng("fsp_pure_states")
    for index in range(int(counts["fsp_pure_states"])):
        tight = index == 0
        base = {
            "case_id": f"separability_fsp_pure_{index:04d}",
            "experiment": "fsp_pure_sanity",
            "separability_class": "FSP_pure",
            "tight_sample": tight,
        }
        try:
            if tight:
                phases = pure_rng.uniform(0.0, 2.0 * math.pi, 3)
                ket = core.equatorial_product_ket(phases)
                rho = np.outer(ket, ket.conj())
            else:
                rho = core.random_product_density(pure_rng)
                phases = None
            angles = _random_angles(pure_rng, cutoff)
            w = core.orthogonal_correlations_from_state(rho)
            radii = core.sector_radii_from_w(w)
            gamma = core.gamma_from_w(w, angles)
            direct_gamma = core.correlations_from_state(
                rho, core.measurement_setting(angles)
            )
            correlation_residual = float(np.max(np.abs(direct_gamma - gamma)))
            residuals = core.density_residuals(rho)
            residuals["gamma_max_abs"] = correlation_residual
            r_max = float(np.max(radii))
            passed = (
                _residual_pass(residuals, tolerances)
                and r_max <= 1.0 + float(tolerances["decomposition_weight"])
            )
            store.add(
                "separability_results.csv",
                {
                    **base,
                    "angles": angles,
                    "equatorial_phases": phases,
                    "sector_radii": radii,
                    "r_max": r_max,
                    "coherence_budget": float(np.sum(radii)),
                    **residuals,
                    "correlation_residual": correlation_residual,
                    "pass": passed,
                    "failure_reason": "" if passed else "FSP pure r_max or residual exceeded tolerance",
                },
            )
        except Exception as exc:
            store.add("separability_results.csv", _case_failure(base, exc))

    mixture_rng = seeds.rng("fsp_mixtures")
    for index in range(int(counts["fsp_mixtures"])):
        base = {
            "case_id": f"separability_fsp_mixture_{index:04d}",
            "experiment": "fsp_mixture_sanity",
            "separability_class": "FSP_mixture",
            "tight_sample": False,
        }
        try:
            rho, weights = core.random_fsp_density(mixture_rng, components=4)
            angles = _random_angles(mixture_rng, cutoff)
            w = core.orthogonal_correlations_from_state(rho)
            radii = core.sector_radii_from_w(w)
            gamma = core.gamma_from_w(w, angles)
            direct_gamma = core.correlations_from_state(
                rho, core.measurement_setting(angles)
            )
            correlation_residual = float(np.max(np.abs(direct_gamma - gamma)))
            residuals = core.density_residuals(rho)
            residuals["gamma_max_abs"] = correlation_residual
            r_max = float(np.max(radii))
            weight_sum_abs = abs(float(np.sum(weights)) - 1.0)
            minimum_weight = float(np.min(weights))
            passed = (
                _residual_pass(residuals, tolerances)
                and r_max <= 1.0 + float(tolerances["decomposition_weight"])
                and weight_sum_abs <= float(tolerances["decomposition_weight"])
                and minimum_weight >= -float(tolerances["decomposition_weight"])
            )
            store.add(
                "separability_results.csv",
                {
                    **base,
                    "angles": angles,
                    "mixture_weights": weights,
                    "weight_sum_abs": weight_sum_abs,
                    "minimum_component_weight": minimum_weight,
                    "sector_radii": radii,
                    "r_max": r_max,
                    "coherence_budget": float(np.sum(radii)),
                    **residuals,
                    "correlation_residual": correlation_residual,
                    "pass": passed,
                    "failure_reason": "" if passed else "FSP mixture r_max, weight, or residual exceeded tolerance",
                },
            )
        except Exception as exc:
            store.add("separability_results.csv", _case_failure(base, exc))


def _run_rank_one_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    rng = seeds.rng("rank_one")
    tolerances = config["tolerances"]
    margin = float(config["boundary_margin_delta"])
    total = int(counts["rank_one_cases"])
    canonical_count = int(counts["rank_one_canonical_cases"])
    reduction_limit = float(tolerances["reduction_abs"])
    cutoff = float(config["angle_cutoff_rad"])
    for index in range(total):
        canonical = index < canonical_count
        base = {
            "case_id": f"reduction_rank_one_{index:04d}",
            "experiment": "rank_one_reduction",
            "reduction_type": "rank_one",
            "canonical_aligned": canonical,
        }
        try:
            n = np.array([1.0, 0.0]) if canonical else _unit_vector(rng, 2)
            omega_direction = _unit_vector(rng, 4).reshape((2, 2), order="F")
            t_analytic = core.rank_one_radial_bound(omega_direction)
            budget_function = lambda scale: float(
                np.sum(np.abs(core.bipartite_Z(scale * omega_direction)))
            )
            construction_scale, boundary_budget, ulp_steps = _ulp_inward_scale(
                t_analytic,
                budget_function,
                2.0,
                float(config["tiny_quadratic_negative_tolerance"]),
            )
            omega_inside = (1.0 - margin) * t_analytic * omega_direction
            omega_boundary = construction_scale * omega_direction
            omega_outside = (1.0 + margin) * t_analytic * omega_direction
            inside = core.construct_rank_one_product_state(
                n,
                omega_inside,
                budget_tolerance=float(
                    config["tiny_quadratic_negative_tolerance"]
                ),
            )
            boundary = core.construct_rank_one_product_state(
                n,
                omega_boundary,
                budget_tolerance=float(
                    config["tiny_quadratic_negative_tolerance"]
                ),
            )
            angles = _random_angles(rng, cutoff)
            raw_gamma = core.gamma_from_w(boundary.w, angles)
            raw_gamma_tensor = core.unvectorize_afast(raw_gamma)
            canonical_raw_residual = (
                float(
                    np.max(
                        np.abs(
                            raw_gamma_tensor[:, :, 1]
                            - math.cos(angles[2]) * raw_gamma_tensor[:, :, 0]
                        )
                    )
                )
                if canonical
                else None
            )
            outside_rejected = False
            outside_message = ""
            try:
                core.construct_rank_one_product_state(
                    n,
                    omega_outside,
                    budget_tolerance=float(
                        config["tiny_quadratic_negative_tolerance"]
                    ),
                )
            except ValueError as exc:
                outside_rejected = True
                outside_message = str(exc)

            inside_budget = float(np.sum(np.abs(core.bipartite_Z(omega_inside))))
            outside_budget = float(np.sum(np.abs(core.bipartite_Z(omega_outside))))
            w_tensor = core.unvectorize_afast(boundary.w)
            unfolding = np.column_stack(
                [
                    core.vectorize_slice_afast(w_tensor[:, :, c_index])
                    for c_index in range(2)
                ]
            )
            singular_values = np.linalg.svd(unfolding, compute_uv=False)
            rank_tolerance = max(unfolding.shape) * np.finfo(float).eps * singular_values[0]
            numerical_rank = int(np.sum(singular_values > rank_tolerance))
            canonical_second_slice = float(np.max(np.abs(w_tensor[:, :, 1])))
            inside_pass = _residual_pass(inside.residuals, tolerances)
            boundary_pass = _residual_pass(boundary.residuals, tolerances)
            reduction_residual_keys = (
                "w_max_abs",
                "zeta_factorization_max_abs",
                "budget_identity_abs",
                "unfolding_second_singular_value",
            )
            maximum_reduction_residual = max(
                float(construction.residuals.get(key, 0.0))
                for construction in (inside, boundary)
                for key in reduction_residual_keys
            )
            failures: list[str] = []
            if not inside_pass or not boundary_pass:
                failures.append("rank-one constructive density residual exceeded tolerance")
            if maximum_reduction_residual > reduction_limit:
                failures.append("rank-one factorization/reconstruction residual exceeded tolerance")
            if numerical_rank > 1:
                failures.append(f"mode-C unfolding rank={numerical_rank}>1")
            if canonical and canonical_second_slice > reduction_limit:
                failures.append("canonical W^(2) slice is nonzero")
            if (
                canonical
                and canonical_raw_residual is not None
                and canonical_raw_residual > reduction_limit
            ):
                failures.append(
                    "canonical raw Gamma^(2)=cos(alpha_C)Gamma^(1) condition failed"
                )
            if not outside_rejected:
                failures.append("outside two-body data were not rejected")
            if not (inside_budget < 2.0 and boundary_budget <= 2.0 and outside_budget > 2.0):
                failures.append("rank-one interior/boundary/exterior classification failed")
            store.add(
                "reduction_results.csv",
                {
                    **base,
                    "n": n,
                    "angles": angles,
                    "omega_direction": omega_direction,
                    "t_analytic": t_analytic,
                    "construction_scale": construction_scale,
                    "boundary_scale_abs_adjustment": abs(t_analytic - construction_scale),
                    "boundary_budget_gap": 2.0 - boundary_budget,
                    "boundary_ulp_steps": ulp_steps,
                    "inside_budget": inside_budget,
                    "boundary_budget": boundary_budget,
                    "outside_budget": outside_budget,
                    "classification_margin": margin,
                    "unfolding_singular_values": singular_values,
                    "unfolding_rank": numerical_rank,
                    "unfolding_second_singular_value": float(singular_values[-1]),
                    "canonical_second_slice_max_abs": canonical_second_slice,
                    "canonical_raw_condition_max_abs": canonical_raw_residual,
                    "inside_residuals": inside.residuals,
                    "boundary_residuals": boundary.residuals,
                    "maximum_reduction_residual": maximum_reduction_residual,
                    "outside_rejected": outside_rejected,
                    "outside_rejection_message": outside_message,
                    "pass": not failures,
                    "failure_reason": "; ".join(failures),
                },
            )
        except Exception as exc:
            store.add("reduction_results.csv", _case_failure(base, exc))


def _run_degenerate_experiments(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    tolerances = config["tolerances"]
    cutoff = float(config["angle_cutoff_rad"])
    margin = float(config["boundary_margin_delta"])
    reduction_limit = float(tolerances["reduction_abs"])
    solver_name, solver_options = _solver_options(config, "primary")
    party_names = "ABC"

    one_rng = seeds.rng("one_degenerate")
    one_count = int(counts["one_degenerate_directions_per_configuration"])
    for party in range(3):
        order = core.one_degenerate_order(party)
        first, second, _ = order
        for sign in (-1, 1):
            for index in range(one_count):
                base = {
                    "case_id": (
                        f"reduction_one_degenerate_{party_names[party]}_"
                        f"s{sign:+d}_{index:04d}"
                    ),
                    "experiment": "one_degenerate_reduction",
                    "reduction_type": "one_degenerate",
                    "degenerate_party": party_names[party],
                    "degenerate_party_index": party,
                    "degenerate_sign": sign,
                    "configuration_index": index,
                }
                try:
                    raw_surviving = np.asarray(one_rng.normal(size=(2, 2)), dtype=float)
                    full_raw_tensor = core.embed_one_degenerate(
                        raw_surviving, party, sign
                    )
                    full_raw_direction = core.vectorize_afast(full_raw_tensor)
                    full_direction = full_raw_direction / np.linalg.norm(
                        full_raw_direction
                    )
                    direction_tensor = core.unvectorize_afast(full_direction)
                    surviving_direction, pattern_residual = core.extract_one_degenerate(
                        direction_tensor, party, sign
                    )
                    nondegenerate_angles = {
                        first: float(one_rng.uniform(cutoff, math.pi - cutoff)),
                        second: float(one_rng.uniform(cutoff, math.pi - cutoff)),
                    }
                    first_angle = nondegenerate_angles[first]
                    second_angle = nondegenerate_angles[second]
                    t_analytic = core.one_degenerate_radial_bound(
                        surviving_direction, first_angle, second_angle
                    )
                    inside_scale = (1.0 - margin) * t_analytic
                    outside_scale = (1.0 + margin) * t_analytic
                    budget_at_scale = lambda scale: _one_degenerate_reduced_budget(
                        scale * surviving_direction,
                        first_angle,
                        second_angle,
                    )
                    boundary_scale, boundary_budget, boundary_ulp_steps = (
                        _ulp_inward_scale(
                            t_analytic,
                            budget_at_scale,
                            2.0,
                            float(config["tiny_quadratic_negative_tolerance"]),
                        )
                    )
                    inside_budget = budget_at_scale(inside_scale)
                    outside_budget = budget_at_scale(outside_scale)
                    inside = core.construct_one_degenerate_state(
                        inside_scale * surviving_direction,
                        party,
                        sign,
                        nondegenerate_angles,
                        budget_tolerance=float(
                            config["tiny_quadratic_negative_tolerance"]
                        ),
                    )
                    boundary = core.construct_one_degenerate_state(
                        boundary_scale * surviving_direction,
                        party,
                        sign,
                        nondegenerate_angles,
                        budget_tolerance=float(
                            config["tiny_quadratic_negative_tolerance"]
                        ),
                    )
                    outside_rejected = False
                    outside_message = ""
                    try:
                        core.construct_one_degenerate_state(
                            outside_scale * surviving_direction,
                            party,
                            sign,
                            nondegenerate_angles,
                            budget_tolerance=float(
                                config["tiny_quadratic_negative_tolerance"]
                            ),
                        )
                    except ValueError as exc:
                        outside_rejected = True
                        outside_message = str(exc)
                    radial = optim.solve_radial_sdp(
                        full_direction,
                        measurements=boundary.measurements,
                        solver=solver_name,
                        solver_options=solver_options,
                    )
                    solver_failures, radial_abs_error, radial_rel_error = (
                        _radial_solver_failures(radial, t_analytic, tolerances)
                    )
                    permutation_residuals = core.permutation_roundtrip_residuals(
                        core.unvectorize_afast(boundary.gamma), boundary.rho, order
                    )
                    construction_residual_values = [
                        float(value)
                        for construction in (inside, boundary)
                        for key, value in construction.residuals.items()
                        if key
                        in {
                            "hermiticity_fro",
                            "trace_abs",
                            "psd_violation",
                            "gamma_max_abs",
                            "consistency_max_abs",
                        }
                    ]
                    maximum_reduction_residual = max(
                        [pattern_residual]
                        + list(permutation_residuals.values())
                        + construction_residual_values
                    )
                    failures = list(solver_failures)
                    if pattern_residual > reduction_limit:
                        failures.append("one-degenerate source consistency failed")
                    if not _residual_pass(inside.residuals, tolerances) or not _residual_pass(
                        boundary.residuals, tolerances
                    ):
                        failures.append("one-degenerate construction residual exceeded tolerance")
                    if max(permutation_residuals.values()) > reduction_limit:
                        failures.append("one-degenerate party permutation roundtrip failed")
                    if not outside_rejected:
                        failures.append("one-degenerate exterior point was not rejected")
                    if not (
                        inside_budget < 2.0
                        and boundary_budget <= 2.0
                        and outside_budget > 2.0
                    ):
                        failures.append(
                            "one-degenerate interior/boundary/exterior classification failed"
                        )
                    store.add(
                        "reduction_results.csv",
                        {
                            **base,
                            "canonical_order": order,
                            "nondegenerate_angles": nondegenerate_angles,
                            "full_direction": full_direction,
                            "full_direction_norm": float(np.linalg.norm(full_direction)),
                            "surviving_direction": surviving_direction,
                            "source_consistency_max_abs": pattern_residual,
                            "t_analytic": t_analytic,
                            "t_sdp": radial.t_value,
                            "radial_abs_error": radial_abs_error,
                            "radial_rel_error": radial_rel_error,
                            "solver": solver_name,
                            "solver_options": radial.solver_options,
                            "solver_status": radial.status,
                            "solver_iterations": radial.iterations,
                            "solver_solve_time": radial.solve_time,
                            "solver_setup_time": radial.setup_time,
                            "solver_objective": radial.objective,
                            "solver_trace_residual": radial.trace_residual,
                            "solver_hermiticity_residual": radial.hermiticity_residual,
                            "solver_minimum_eigenvalue": radial.minimum_eigenvalue,
                            "solver_psd_violation": radial.psd_violation,
                            "solver_correlation_residual": radial.correlation_residual,
                            "solver_correlation_imaginary_residual": radial.correlation_imaginary_residual,
                            "solver_maximum_primal_residual": radial.maximum_primal_residual,
                            "inside_scale": inside_scale,
                            "construction_scale": boundary_scale,
                            "outside_scale": outside_scale,
                            "inside_budget": inside_budget,
                            "boundary_budget": boundary_budget,
                            "outside_budget": outside_budget,
                            "boundary_scale_abs_adjustment": abs(
                                t_analytic - boundary_scale
                            ),
                            "boundary_budget_gap": 2.0 - boundary_budget,
                            "boundary_ulp_steps": boundary_ulp_steps,
                            "classification_margin": margin,
                            "inside_residuals": inside.residuals,
                            "boundary_residuals": boundary.residuals,
                            "permutation_residuals": permutation_residuals,
                            "maximum_reduction_residual": maximum_reduction_residual,
                            "outside_rejected": outside_rejected,
                            "outside_rejection_message": outside_message,
                            "pass": not failures,
                            "failure_reason": "; ".join(failures),
                        },
                    )
                except Exception as exc:
                    store.add("reduction_results.csv", _case_failure(base, exc))

    two_rng = seeds.rng("two_degenerate")
    two_count = int(counts["two_degenerate_directions_per_configuration"])
    for remaining_party in range(3):
        order = core.two_degenerate_order(remaining_party)
        for signs in itertools.product((-1, 1), repeat=2):
            for index in range(two_count):
                base = {
                    "case_id": (
                        f"reduction_two_degenerate_{party_names[remaining_party]}_"
                        f"s{signs[0]:+d}{signs[1]:+d}_{index:04d}"
                    ),
                    "experiment": "two_degenerate_reduction",
                    "reduction_type": "two_degenerate",
                    "remaining_party": party_names[remaining_party],
                    "remaining_party_index": remaining_party,
                    "degenerate_signs": signs,
                    "configuration_index": index,
                }
                try:
                    raw_g = np.asarray(two_rng.normal(size=2), dtype=float)
                    full_raw_tensor = core.embed_two_degenerate(
                        raw_g, remaining_party, signs
                    )
                    full_raw_direction = core.vectorize_afast(full_raw_tensor)
                    full_direction = full_raw_direction / np.linalg.norm(
                        full_raw_direction
                    )
                    direction_tensor = core.unvectorize_afast(full_direction)
                    g_direction, pattern_residual = core.extract_two_degenerate(
                        direction_tensor, remaining_party, signs
                    )
                    alpha = float(two_rng.uniform(cutoff, math.pi - cutoff))
                    t_analytic = core.two_degenerate_radial_bound(
                        g_direction, alpha
                    )
                    inside_scale = (1.0 - margin) * t_analytic
                    outside_scale = (1.0 + margin) * t_analytic
                    ellipse_right = math.sin(alpha) ** 2
                    boundary_scale, boundary_ellipse, boundary_ulp_steps = (
                        _ulp_inward_scale(
                            t_analytic,
                            lambda scale: core.bloch_ellipse_value(
                                scale * g_direction, alpha
                            ),
                            ellipse_right,
                            float(config["tiny_quadratic_negative_tolerance"]),
                        )
                    )
                    inside_ellipse = core.bloch_ellipse_value(
                        inside_scale * g_direction, alpha
                    )
                    outside_ellipse = core.bloch_ellipse_value(
                        outside_scale * g_direction, alpha
                    )
                    inside = core.construct_two_degenerate_state(
                        inside_scale * g_direction,
                        remaining_party,
                        alpha,
                        signs,
                        ellipse_tolerance=float(
                            config["tiny_quadratic_negative_tolerance"]
                        ),
                    )
                    boundary = core.construct_two_degenerate_state(
                        boundary_scale * g_direction,
                        remaining_party,
                        alpha,
                        signs,
                        ellipse_tolerance=float(
                            config["tiny_quadratic_negative_tolerance"]
                        ),
                    )
                    outside_rejected = False
                    outside_message = ""
                    try:
                        core.construct_two_degenerate_state(
                            outside_scale * g_direction,
                            remaining_party,
                            alpha,
                            signs,
                            ellipse_tolerance=float(
                                config["tiny_quadratic_negative_tolerance"]
                            ),
                        )
                    except ValueError as exc:
                        outside_rejected = True
                        outside_message = str(exc)
                    radial = optim.solve_radial_sdp(
                        full_direction,
                        measurements=boundary.measurements,
                        solver=solver_name,
                        solver_options=solver_options,
                    )
                    solver_failures, radial_abs_error, radial_rel_error = (
                        _radial_solver_failures(radial, t_analytic, tolerances)
                    )
                    permutation_residuals = core.permutation_roundtrip_residuals(
                        core.unvectorize_afast(boundary.gamma), boundary.rho, order
                    )
                    construction_residual_values = [
                        float(value)
                        for construction in (inside, boundary)
                        for key, value in construction.residuals.items()
                        if key
                        in {
                            "hermiticity_fro",
                            "trace_abs",
                            "psd_violation",
                            "gamma_max_abs",
                            "consistency_max_abs",
                        }
                    ]
                    maximum_reduction_residual = max(
                        [pattern_residual]
                        + list(permutation_residuals.values())
                        + construction_residual_values
                    )
                    failures = list(solver_failures)
                    if pattern_residual > reduction_limit:
                        failures.append("two-degenerate sign-pattern consistency failed")
                    if not _residual_pass(inside.residuals, tolerances) or not _residual_pass(
                        boundary.residuals, tolerances
                    ):
                        failures.append("two-degenerate construction residual exceeded tolerance")
                    if max(permutation_residuals.values()) > reduction_limit:
                        failures.append("two-degenerate party permutation roundtrip failed")
                    if not outside_rejected:
                        failures.append("two-degenerate exterior point was not rejected")
                    if not (
                        inside_ellipse < ellipse_right
                        and boundary_ellipse <= ellipse_right
                        and outside_ellipse > ellipse_right
                    ):
                        failures.append(
                            "two-degenerate interior/boundary/exterior classification failed"
                        )
                    store.add(
                        "reduction_results.csv",
                        {
                            **base,
                            "canonical_order": order,
                            "remaining_angle": alpha,
                            "full_direction": full_direction,
                            "full_direction_norm": float(np.linalg.norm(full_direction)),
                            "reduced_direction": g_direction,
                            "source_consistency_max_abs": pattern_residual,
                            "t_analytic": t_analytic,
                            "t_sdp": radial.t_value,
                            "radial_abs_error": radial_abs_error,
                            "radial_rel_error": radial_rel_error,
                            "solver": solver_name,
                            "solver_options": radial.solver_options,
                            "solver_status": radial.status,
                            "solver_iterations": radial.iterations,
                            "solver_solve_time": radial.solve_time,
                            "solver_setup_time": radial.setup_time,
                            "solver_objective": radial.objective,
                            "solver_trace_residual": radial.trace_residual,
                            "solver_hermiticity_residual": radial.hermiticity_residual,
                            "solver_minimum_eigenvalue": radial.minimum_eigenvalue,
                            "solver_psd_violation": radial.psd_violation,
                            "solver_correlation_residual": radial.correlation_residual,
                            "solver_correlation_imaginary_residual": radial.correlation_imaginary_residual,
                            "solver_maximum_primal_residual": radial.maximum_primal_residual,
                            "inside_scale": inside_scale,
                            "construction_scale": boundary_scale,
                            "outside_scale": outside_scale,
                            "ellipse_right": ellipse_right,
                            "inside_ellipse_value": inside_ellipse,
                            "boundary_ellipse_value": boundary_ellipse,
                            "outside_ellipse_value": outside_ellipse,
                            "boundary_scale_abs_adjustment": abs(
                                t_analytic - boundary_scale
                            ),
                            "boundary_ellipse_gap": ellipse_right
                            - boundary_ellipse,
                            "boundary_ulp_steps": boundary_ulp_steps,
                            "classification_margin": margin,
                            "inside_residuals": inside.residuals,
                            "boundary_residuals": boundary.residuals,
                            "permutation_residuals": permutation_residuals,
                            "maximum_reduction_residual": maximum_reduction_residual,
                            "outside_rejected": outside_rejected,
                            "outside_rejection_message": outside_message,
                            "pass": not failures,
                            "failure_reason": "; ".join(failures),
                        },
                    )
                except Exception as exc:
                    store.add("reduction_results.csv", _case_failure(base, exc))

    three_rng = seeds.rng("three_degenerate")
    three_count = int(counts["three_degenerate_directions_per_configuration"])
    for signs in itertools.product((-1, 1), repeat=3):
        for index in range(three_count):
            base = {
                "case_id": (
                    "reduction_three_degenerate_"
                    f"s{signs[0]:+d}{signs[1]:+d}{signs[2]:+d}_{index:04d}"
                ),
                "experiment": "three_degenerate_reduction",
                "reduction_type": "three_degenerate",
                "degenerate_signs": signs,
                "configuration_index": index,
            }
            try:
                raw_g = float(three_rng.normal())
                if raw_g == 0.0:
                    raise RuntimeError("random generator returned a zero scalar direction")
                full_raw_tensor = core.embed_three_degenerate(raw_g, signs)
                full_raw_direction = core.vectorize_afast(full_raw_tensor)
                full_direction = full_raw_direction / np.linalg.norm(full_raw_direction)
                direction_tensor = core.unvectorize_afast(full_direction)
                g_direction, pattern_residual = core.extract_three_degenerate(
                    direction_tensor, signs
                )
                t_analytic = core.three_degenerate_radial_bound(g_direction)
                inside_scale = (1.0 - margin) * t_analytic
                outside_scale = (1.0 + margin) * t_analytic
                boundary_scale, boundary_value, boundary_ulp_steps = (
                    _ulp_inward_scale(
                        t_analytic,
                        lambda scale: abs(scale * g_direction),
                        1.0,
                        float(config["tiny_quadratic_negative_tolerance"]),
                    )
                )
                inside_value = abs(inside_scale * g_direction)
                outside_value = abs(outside_scale * g_direction)
                inside = core.construct_three_degenerate_state(
                    inside_scale * g_direction,
                    signs,
                    scalar_tolerance=float(
                        config["tiny_quadratic_negative_tolerance"]
                    ),
                )
                boundary = core.construct_three_degenerate_state(
                    boundary_scale * g_direction,
                    signs,
                    scalar_tolerance=float(
                        config["tiny_quadratic_negative_tolerance"]
                    ),
                )
                outside_rejected = False
                outside_message = ""
                try:
                    core.construct_three_degenerate_state(
                        outside_scale * g_direction,
                        signs,
                        scalar_tolerance=float(
                            config["tiny_quadratic_negative_tolerance"]
                        ),
                    )
                except ValueError as exc:
                    outside_rejected = True
                    outside_message = str(exc)
                radial = optim.solve_radial_sdp(
                    full_direction,
                    measurements=boundary.measurements,
                    solver=solver_name,
                    solver_options=solver_options,
                )
                solver_failures, radial_abs_error, radial_rel_error = (
                    _radial_solver_failures(radial, t_analytic, tolerances)
                )
                construction_residual_values = [
                    float(value)
                    for construction in (inside, boundary)
                    for key, value in construction.residuals.items()
                    if key
                    in {
                        "hermiticity_fro",
                        "trace_abs",
                        "psd_violation",
                        "gamma_max_abs",
                        "consistency_max_abs",
                    }
                ]
                maximum_reduction_residual = max(
                    [pattern_residual] + construction_residual_values
                )
                failures = list(solver_failures)
                if pattern_residual > reduction_limit:
                    failures.append("three-degenerate sign-pattern consistency failed")
                if not _residual_pass(inside.residuals, tolerances) or not _residual_pass(
                    boundary.residuals, tolerances
                ):
                    failures.append("three-degenerate construction residual exceeded tolerance")
                if not outside_rejected:
                    failures.append("three-degenerate exterior point was not rejected")
                if not (
                    inside_value < 1.0
                    and boundary_value <= 1.0
                    and outside_value > 1.0
                ):
                    failures.append(
                        "three-degenerate interior/boundary/exterior classification failed"
                    )
                store.add(
                    "reduction_results.csv",
                    {
                        **base,
                        "full_direction": full_direction,
                        "full_direction_norm": float(np.linalg.norm(full_direction)),
                        "reduced_direction": g_direction,
                        "source_consistency_max_abs": pattern_residual,
                        "t_analytic": t_analytic,
                        "t_sdp": radial.t_value,
                        "radial_abs_error": radial_abs_error,
                        "radial_rel_error": radial_rel_error,
                        "solver": solver_name,
                        "solver_options": radial.solver_options,
                        "solver_status": radial.status,
                        "solver_iterations": radial.iterations,
                        "solver_solve_time": radial.solve_time,
                        "solver_setup_time": radial.setup_time,
                        "solver_objective": radial.objective,
                        "solver_trace_residual": radial.trace_residual,
                        "solver_hermiticity_residual": radial.hermiticity_residual,
                        "solver_minimum_eigenvalue": radial.minimum_eigenvalue,
                        "solver_psd_violation": radial.psd_violation,
                        "solver_correlation_residual": radial.correlation_residual,
                        "solver_correlation_imaginary_residual": radial.correlation_imaginary_residual,
                        "solver_maximum_primal_residual": radial.maximum_primal_residual,
                        "inside_scale": inside_scale,
                        "construction_scale": boundary_scale,
                        "outside_scale": outside_scale,
                        "inside_interval_abs": inside_value,
                        "boundary_interval_abs": boundary_value,
                        "outside_interval_abs": outside_value,
                        "boundary_scale_abs_adjustment": abs(
                            t_analytic - boundary_scale
                        ),
                        "boundary_interval_gap": 1.0 - boundary_value,
                        "boundary_ulp_steps": boundary_ulp_steps,
                        "classification_margin": margin,
                        "inside_residuals": inside.residuals,
                        "boundary_residuals": boundary.residuals,
                        "maximum_reduction_residual": maximum_reduction_residual,
                        "outside_rejected": outside_rejected,
                        "outside_rejection_message": outside_message,
                        "pass": not failures,
                        "failure_reason": "; ".join(failures),
                    },
                )
            except Exception as exc:
                store.add("reduction_results.csv", _case_failure(base, exc))


def _run_conditioning_experiment(
    config: Mapping[str, Any],
    counts: Mapping[str, Any],
    seeds: SeedRegistry,
    store: ResultStore,
) -> None:
    rng = seeds.rng("conditioning")
    count = int(counts["conditioning_cases"])
    transform_tolerance = float(config["tolerances"]["transform_abs"])
    machine_epsilon = float(np.finfo(float).eps)
    conditioning_parameters = config["conditioning_parameters"]
    endpoint_distance_max = float(
        conditioning_parameters["endpoint_distance_max"]
    )
    endpoint_distance_min = float(
        conditioning_parameters["endpoint_distance_min"]
    )
    roundtrip_bound_factor = float(
        conditioning_parameters["roundtrip_bound_factor"]
    )
    endpoint_distances = np.geomspace(
        endpoint_distance_max, endpoint_distance_min, count
    )
    reference_angles = (math.pi / 2.0, math.pi / 3.0, 2.0 * math.pi / 3.0)
    for index, endpoint_distance in enumerate(endpoint_distances):
        party = index % 3
        near_pi = bool((index // 3) % 2)
        angles = list(reference_angles)
        angles[party] = (
            math.pi - float(endpoint_distance)
            if near_pi
            else float(endpoint_distance)
        )
        base = {
            "case_id": f"conditioning_{index:04d}",
            "experiment": "coordinate_conditioning",
            "reduction_type": "conditioning",
            "near_singular_party": "ABC"[party],
            "near_endpoint": "pi" if near_pi else "zero",
            "endpoint_distance": float(endpoint_distance),
            "angles": tuple(angles),
        }
        try:
            w = _unit_vector(rng, 8)
            raw_budget = core.coherence_budget_from_w(w)
            if raw_budget <= 0.0:
                raise ArithmeticError("conditioning sample has zero coherence budget")
            w = (2.0 / raw_budget) * w
            gamma = core.gamma_from_w(w, angles)
            recovered = core.w_from_gamma(gamma, angles)
            roundtrip_max_abs = float(np.max(np.abs(recovered - w)))
            roundtrip_l2 = float(np.linalg.norm(recovered - w))
            conditions = core.coordinate_condition_numbers(angles)
            global_condition = float(conditions["global"])
            roundtrip_bound = max(
                transform_tolerance,
                roundtrip_bound_factor
                * machine_epsilon
                * global_condition
                * max(1.0, float(np.linalg.norm(w))),
            )

            perturbation_direction = _unit_vector(rng, 8)
            perturbation_scale = machine_epsilon * max(
                1.0, float(np.linalg.norm(gamma))
            )
            perturbation = perturbation_scale * perturbation_direction
            noisy_recovered = core.w_from_gamma(gamma + perturbation, angles)
            noisy_w_error = float(np.linalg.norm(noisy_recovered - w))
            relative_input_noise = float(
                np.linalg.norm(perturbation)
                / max(float(np.linalg.norm(gamma)), np.finfo(float).tiny)
            )
            relative_output_error = float(
                noisy_w_error
                / max(float(np.linalg.norm(w)), np.finfo(float).tiny)
            )
            observed_relative_amplification = (
                relative_output_error / relative_input_noise
            )
            finite_values = (
                roundtrip_max_abs,
                roundtrip_l2,
                global_condition,
                roundtrip_bound,
                perturbation_scale,
                noisy_w_error,
                relative_input_noise,
                relative_output_error,
                observed_relative_amplification,
            )
            passed = all(math.isfinite(value) for value in finite_values) and (
                roundtrip_max_abs <= roundtrip_bound
            )
            store.add(
                "reduction_results.csv",
                {
                    **base,
                    "w": w,
                    "gamma": gamma,
                    "coherence_budget": core.coherence_budget_from_w(w),
                    "condition_numbers": conditions,
                    "global_condition_number": global_condition,
                    "roundtrip_max_abs": roundtrip_max_abs,
                    "roundtrip_l2_error": roundtrip_l2,
                    "roundtrip_acceptance_bound": roundtrip_bound,
                    "roundtrip_bound_factor": roundtrip_bound_factor,
                    "endpoint_distance_schedule_max": endpoint_distance_max,
                    "endpoint_distance_schedule_min": endpoint_distance_min,
                    "machine_epsilon": machine_epsilon,
                    "perturbation_scale": perturbation_scale,
                    "relative_input_noise": relative_input_noise,
                    "relative_output_error": relative_output_error,
                    "noisy_w_l2_error": noisy_w_error,
                    "observed_relative_amplification": observed_relative_amplification,
                    "pass": passed,
                    "failure_reason": ""
                    if passed
                    else "conditioning roundtrip exceeded its condition-number-scaled bound",
                },
            )
        except Exception as exc:
            store.add("reduction_results.csv", _case_failure(base, exc))


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return None
    return float(np.percentile(np.asarray(finite), percentile))


def _summarize_rows(store: ResultStore) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    optimal_inaccurate = 0
    solver_status_counts: dict[str, int] = {}
    all_failures: list[dict[str, Any]] = []
    for filename, rows in store.rows.items():
        passed = sum(bool(row.get("pass", False)) for row in rows)
        failures = [row for row in rows if not bool(row.get("pass", False))]
        for row in rows:
            status = str(row.get("solver_status", "")).lower()
            if status:
                solver_status_counts[status] = solver_status_counts.get(status, 0) + 1
            if status == "optimal_inaccurate":
                optimal_inaccurate += 1
        metric_names = sorted(
            {
                key
                for row in rows
                for key, value in row.items()
                if isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                and (
                    key.endswith("_abs")
                    or key.endswith("_rel")
                    or key.endswith("_fro")
                    or key.endswith("_residual")
                    or key.endswith("_violation")
                    or key.endswith("_gap")
                    or key.endswith("_error")
                )
            }
        )
        metrics: dict[str, Any] = {}
        for name in metric_names:
            values = [
                float(row[name])
                for row in rows
                if name in row
                and isinstance(row[name], (int, float, np.integer, np.floating))
                and not isinstance(row[name], (bool, np.bool_))
                and math.isfinite(float(row[name]))
            ]
            if values:
                metrics[name] = {
                    "count": len(values),
                    "maximum": max(values),
                    "p95": _percentile(values, 95.0),
                }
        summaries[filename] = {
            "count": len(rows),
            "passed": passed,
            "failed": len(failures),
            "experiment_counts": {
                experiment: sum(
                    str(row.get("experiment", "")) == experiment for row in rows
                )
                for experiment in sorted(
                    {str(row.get("experiment", "")) for row in rows}
                )
            },
            "metrics": metrics,
        }
        all_failures.extend(
            {
                "file": filename,
                "case_id": row.get("case_id"),
                "experiment": row.get("experiment"),
                "reason": row.get("failure_reason", "unspecified failure"),
            }
            for row in failures
        )
    return {
        "artifacts": summaries,
        "solver_status_counts": solver_status_counts,
        "optimal_inaccurate_count": optimal_inaccurate,
        "over_tolerance_count": len(all_failures),
        "failed_cases": all_failures,
}


def _expected_row_counts(
    config: Mapping[str, Any], mode: str
) -> dict[str, int]:
    counts = config[mode]
    radial_primary = len(config["measurement_settings"]) * int(
        counts["radial_directions_per_setting"]
    )
    radial_secondary = min(
        int(counts["secondary_solver_cases"]), radial_primary
    )
    return {
        "radial_sdp_results.csv": radial_primary + radial_secondary,
        "reconstruction_results.csv": 3 * radial_primary,
        "random_state_results.csv": int(counts["ginibre_states"])
        + int(counts["haar_states"]),
        "support_function_results.csv": 3 * len(config["measurement_settings"])
        + int(counts["support_random_functionals"]),
        "separability_results.csv": int(counts["bsp_constructions"])
        + int(counts["fsp_pure_states"])
        + int(counts["fsp_mixtures"]),
        "reduction_results.csv": int(counts["rank_one_cases"])
        + 6 * int(counts["one_degenerate_directions_per_configuration"])
        + 12 * int(counts["two_degenerate_directions_per_configuration"])
        + 8 * int(counts["three_degenerate_directions_per_configuration"])
        + int(counts["conditioning_cases"]),
    }


def _acceptance(
    config: Mapping[str, Any],
    mode: str,
    store: ResultStore,
    summary_rows: Mapping[str, Any],
) -> dict[str, Any]:
    counts = config[mode]
    expected_counts = _expected_row_counts(config, mode)
    actual_counts = {name: len(rows) for name, rows in store.rows.items()}
    expected_nonempty = set(store.rows)
    nonempty = {name for name, rows in store.rows.items() if rows}
    radial_rows = store.rows["radial_sdp_results.csv"]
    reconstruction_rows = store.rows["reconstruction_results.csv"]
    random_rows = store.rows["random_state_results.csv"]
    support_rows = store.rows["support_function_results.csv"]
    separability_rows = store.rows["separability_results.csv"]
    reduction_rows = store.rows["reduction_results.csv"]
    primary_name = str(config["solvers"]["primary"]["name"]).upper()
    secondary_name = str(config["solvers"]["secondary"]["name"]).upper()
    radial_per_setting = int(counts["radial_directions_per_setting"])
    radial_primary = len(config["measurement_settings"]) * radial_per_setting
    radial_secondary = min(int(counts["secondary_solver_cases"]), radial_primary)

    measurement_setting_coverage = all(
        sum(
            str(row.get("solver", "")).upper() == primary_name
            and row.get("setting") == setting["name"]
            for row in radial_rows
        )
        == radial_per_setting
        for setting in config["measurement_settings"]
    )
    reconstruction_region_coverage = all(
        sum(row.get("region") == region for row in reconstruction_rows)
        == radial_primary
        for region in ("interior", "boundary", "solver_mixture_interior")
    )
    support_coverage = (
        sum(row.get("case_kind") == "representative" for row in support_rows)
        == 3 * len(config["measurement_settings"])
        and sum(
            row.get("case_kind") == "random_real_coefficients"
            for row in support_rows
        )
        == int(counts["support_random_functionals"])
    )
    random_state_coverage = (
        sum(
            row.get("ensemble") == "ginibre_hilbert_schmidt"
            for row in random_rows
        )
        == int(counts["ginibre_states"])
        and sum(row.get("ensemble") == "haar_pure" for row in random_rows)
        == int(counts["haar_states"])
    )
    separability_coverage = (
        sum(row.get("separability_class") == "BSP" for row in separability_rows)
        == int(counts["bsp_constructions"])
        and sum(
            row.get("separability_class") == "FSP_pure"
            for row in separability_rows
        )
        == int(counts["fsp_pure_states"])
        and sum(
            row.get("separability_class") == "FSP_mixture"
            for row in separability_rows
        )
        == int(counts["fsp_mixtures"])
    )
    rank_one_rows = [
        row for row in reduction_rows if row.get("reduction_type") == "rank_one"
    ]
    rank_one_coverage = (
        len(rank_one_rows) == int(counts["rank_one_cases"])
        and sum(bool(row.get("canonical_aligned")) for row in rank_one_rows)
        == int(counts["rank_one_canonical_cases"])
    )
    one_degenerate_coverage = all(
        sum(
            row.get("reduction_type") == "one_degenerate"
            and row.get("degenerate_party_index") == party
            and row.get("degenerate_sign") == sign
            for row in reduction_rows
        )
        == int(counts["one_degenerate_directions_per_configuration"])
        for party in range(3)
        for sign in (-1, 1)
    )
    two_degenerate_coverage = all(
        sum(
            row.get("reduction_type") == "two_degenerate"
            and row.get("remaining_party_index") == party
            and tuple(row.get("degenerate_signs", ())) == signs
            for row in reduction_rows
        )
        == int(counts["two_degenerate_directions_per_configuration"])
        for party in range(3)
        for signs in itertools.product((-1, 1), repeat=2)
    )
    three_degenerate_coverage = all(
        sum(
            row.get("reduction_type") == "three_degenerate"
            and tuple(row.get("degenerate_signs", ())) == signs
            for row in reduction_rows
        )
        == int(counts["three_degenerate_directions_per_configuration"])
        for signs in itertools.product((-1, 1), repeat=3)
    )
    checks = {
        "all_csv_families_nonempty": nonempty == expected_nonempty,
        "exact_artifact_row_counts": actual_counts == expected_counts,
        "primary_radial_case_count": sum(
            str(row.get("solver", "")).upper() == primary_name
            for row in radial_rows
        )
        == radial_primary,
        "secondary_radial_case_count": sum(
            str(row.get("solver", "")).upper() == secondary_name
            for row in radial_rows
        )
        == radial_secondary,
        "measurement_setting_coverage": measurement_setting_coverage,
        "reconstruction_region_coverage": reconstruction_region_coverage,
        "random_state_ensemble_coverage": random_state_coverage,
        "support_case_coverage": support_coverage,
        "separability_case_coverage": separability_coverage,
        "rank_one_case_coverage": rank_one_coverage,
        "one_degenerate_configuration_coverage": one_degenerate_coverage,
        "two_degenerate_configuration_coverage": two_degenerate_coverage,
        "three_degenerate_configuration_coverage": three_degenerate_coverage,
        "conditioning_case_count": sum(
            row.get("reduction_type") == "conditioning" for row in reduction_rows
        )
        == int(counts["conditioning_cases"]),
        "no_over_tolerance_cases": int(summary_rows["over_tolerance_count"]) == 0,
    }
    passed = all(checks.values())
    return {
        "mode": mode,
        "expected_row_counts": expected_counts,
        "actual_row_counts": actual_counts,
        "checks": checks,
        "passed": passed,
        "eligible_for_promotion": mode == "production" and passed,
    }


def _summary_tex(
    summary: Mapping[str, Any],
    store: ResultStore,
    config: Mapping[str, Any],
) -> str:
    """Generate strict numerical macros without qualitative manuscript prose.

    Every reported statistic is recomputed from ``store.rows``.  A selected
    row that lacks a required field, contains a non-finite value, or has an
    unexpected type aborts generation; no manuscript macro receives a silent
    numerical default.
    """

    Predicate = Callable[[Mapping[str, Any]], bool]

    def selected_rows(
        filename: str,
        predicate: Predicate | None = None,
    ) -> list[Mapping[str, Any]]:
        if filename not in store.rows:
            raise KeyError(f"required numerical TeX artifact {filename!r} is missing")
        rows = [
            row
            for row in store.rows[filename]
            if predicate is None or predicate(row)
        ]
        if not rows:
            raise KeyError(
                f"required numerical TeX row selection for {filename!r} is empty"
            )
        return rows

    def required_numeric_values(
        filename: str,
        name: str,
        predicate: Predicate | None = None,
    ) -> list[float]:
        values: list[float] = []
        for row in selected_rows(filename, predicate):
            case_id = row.get("case_id", "<unknown>")
            if name not in row:
                raise KeyError(
                    f"required numerical TeX field {filename}:{name} is missing "
                    f"for case {case_id}"
                )
            value = row[name]
            if (
                not isinstance(value, (int, float, np.integer, np.floating))
                or isinstance(value, (bool, np.bool_))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"required numerical TeX field {filename}:{name} is not a "
                    f"finite number for case {case_id}: {value!r}"
                )
            values.append(float(value))
        return values

    def statistic_of(values: Sequence[float], statistic: str) -> float:
        if not values:
            raise ValueError("cannot summarize an empty numerical sequence")
        if statistic == "maximum":
            return max(float(value) for value in values)
        if statistic == "p95":
            return float(np.percentile(np.asarray(values, dtype=float), 95.0))
        raise ValueError(f"unsupported required statistic {statistic!r}")

    def required_statistic(
        filename: str,
        name: str,
        statistic: str,
        predicate: Predicate | None = None,
    ) -> float:
        return statistic_of(
            required_numeric_values(filename, name, predicate), statistic
        )

    def required_abs_statistic(
        filename: str,
        name: str,
        statistic: str,
        predicate: Predicate | None = None,
    ) -> float:
        values = required_numeric_values(filename, name, predicate)
        return statistic_of([abs(value) for value in values], statistic)

    def required_nested_statistic(
        filename: str,
        container_name: str,
        name: str,
        statistic: str,
        predicate: Predicate | None = None,
    ) -> float:
        values: list[float] = []
        for row in selected_rows(filename, predicate):
            case_id = row.get("case_id", "<unknown>")
            container = row.get(container_name)
            if not isinstance(container, Mapping) or name not in container:
                raise KeyError(
                    f"required nested numerical TeX field {filename}:"
                    f"{container_name}.{name} is missing for case {case_id}"
                )
            value = container[name]
            if (
                not isinstance(value, (int, float, np.integer, np.floating))
                or isinstance(value, (bool, np.bool_))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"required nested numerical TeX field {filename}:"
                    f"{container_name}.{name} is invalid for case {case_id}: "
                    f"{value!r}"
                )
            values.append(float(value))
        return statistic_of(values, statistic)

    def required_count(
        filename: str,
        predicate: Predicate | None = None,
    ) -> int:
        return len(selected_rows(filename, predicate))

    def required_integer_sum(
        filename: str,
        name: str,
        predicate: Predicate | None = None,
    ) -> int:
        values = required_numeric_values(filename, name, predicate)
        if any(not float(value).is_integer() or value < 0.0 for value in values):
            raise ValueError(
                f"required numerical TeX count field {filename}:{name} "
                "contains a non-integer or negative value"
            )
        return sum(int(value) for value in values)

    def required_boolean_values(
        filename: str,
        name: str,
        predicate: Predicate | None = None,
    ) -> list[bool]:
        values: list[bool] = []
        for row in selected_rows(filename, predicate):
            case_id = row.get("case_id", "<unknown>")
            value = row.get(name)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    f"required numerical TeX Boolean {filename}:{name} is "
                    f"missing or invalid for case {case_id}: {value!r}"
                )
            values.append(bool(value))
        return values

    def required_text_values(
        filename: str,
        name: str,
        predicate: Predicate | None = None,
    ) -> list[str]:
        values: list[str] = []
        for row in selected_rows(filename, predicate):
            case_id = row.get("case_id", "<unknown>")
            value = row.get(name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"required numerical TeX text field {filename}:{name} is "
                    f"missing or invalid for case {case_id}: {value!r}"
                )
            values.append(value)
        return values

    def required_mapping_value(
        mapping: Mapping[str, Any], path: Sequence[str], label: str
    ) -> Any:
        value: Any = mapping
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                raise KeyError(f"required numerical TeX metadata {label!r} is missing")
            value = value[key]
        return value

    def latex_safe_text(value: Any, label: str) -> str:
        if value is None:
            raise ValueError(f"required numerical TeX text {label!r} is null")
        text_value = str(value)
        if not text_value:
            raise ValueError(f"required numerical TeX text {label!r} is empty")
        escapes = {
            "\\": r"\textbackslash{}",
            "{": r"\{",
            "}": r"\}",
            "#": r"\#",
            "$": r"\$",
            "%": r"\%",
            "&": r"\&",
            "_": r"\_",
            "^": r"\textasciicircum{}",
            "~": r"\textasciitilde{}",
        }
        return "".join(escapes.get(character, character) for character in text_value)

    macros: dict[str, str] = {}

    def put_macro(name: str, value: str) -> None:
        if TEX_CONTROL_SEQUENCE_PATTERN.fullmatch(name) is None:
            raise ValueError(
                f"invalid TeX control-sequence name for numerical macro: {name!r}"
            )
        if name in macros:
            raise KeyError(f"duplicate numerical TeX macro {name}")
        macros[name] = value

    def put_number(name: str, value: float) -> None:
        put_macro(name, nio.latex_number(float(value)))

    def put_integer(name: str, value: int) -> None:
        if not isinstance(value, (int, np.integer)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise TypeError(f"numerical TeX macro {name} requires an integer")
        put_macro(name, str(int(value)))

    def put_text(name: str, value: Any) -> None:
        put_macro(name, latex_safe_text(value, name))

    radial_file = "radial_sdp_results.csv"
    reconstruction_file = "reconstruction_results.csv"
    random_file = "random_state_results.csv"
    support_file = "support_function_results.csv"
    separability_file = "separability_results.csv"
    reduction_file = "reduction_results.csv"

    primary_name = str(config["solvers"]["primary"]["name"]).upper()
    secondary_name = str(config["solvers"]["secondary"]["name"]).upper()
    is_primary: Predicate = (
        lambda row: str(row.get("solver", "")).upper() == primary_name
    )
    is_secondary: Predicate = (
        lambda row: str(row.get("solver", "")).upper() == secondary_name
    )
    is_interior: Predicate = lambda row: row.get("region") == "interior"
    is_boundary: Predicate = lambda row: row.get("region") == "boundary"
    is_solver_mixture: Predicate = (
        lambda row: row.get("region") == "solver_mixture_interior"
    )
    is_fixed_support: Predicate = (
        lambda row: row.get("case_kind") == "representative"
    )
    is_random_support: Predicate = (
        lambda row: row.get("case_kind") == "random_real_coefficients"
    )
    is_bsp_sanity: Predicate = lambda row: row.get("separability_class") == "BSP"
    is_fsp_pure_sanity: Predicate = (
        lambda row: row.get("separability_class") == "FSP_pure"
    )
    is_fsp_mixture_sanity: Predicate = (
        lambda row: row.get("separability_class") == "FSP_mixture"
    )
    is_rank_one: Predicate = lambda row: row.get("reduction_type") == "rank_one"
    is_one_degenerate: Predicate = (
        lambda row: row.get("reduction_type") == "one_degenerate"
    )
    is_two_degenerate: Predicate = (
        lambda row: row.get("reduction_type") == "two_degenerate"
    )
    is_three_degenerate: Predicate = (
        lambda row: row.get("reduction_type") == "three_degenerate"
    )
    is_conditioning: Predicate = (
        lambda row: row.get("reduction_type") == "conditioning"
    )
    is_reduction_residual: Predicate = lambda row: row.get("reduction_type") in {
        "rank_one",
        "one_degenerate",
        "two_degenerate",
        "three_degenerate",
    }
    is_permutation_case: Predicate = lambda row: row.get("reduction_type") in {
        "one_degenerate",
        "two_degenerate",
    }

    categorical_fields = (
        (radial_file, "solver", {primary_name, secondary_name}),
        (
            random_file,
            "ensemble",
            {"ginibre_hilbert_schmidt", "haar_pure"},
        ),
        (
            reconstruction_file,
            "region",
            {"interior", "boundary", "solver_mixture_interior"},
        ),
        (
            support_file,
            "case_kind",
            {"representative", "random_real_coefficients"},
        ),
        (
            separability_file,
            "separability_class",
            {"BSP", "FSP_pure", "FSP_mixture"},
        ),
        (
            reduction_file,
            "reduction_type",
            {
                "rank_one",
                "one_degenerate",
                "two_degenerate",
                "three_degenerate",
                "conditioning",
            },
        ),
    )
    for filename, field_name, allowed in categorical_fields:
        values = required_text_values(filename, field_name)
        unexpected = sorted(set(values) - allowed)
        if unexpected:
            raise ValueError(
                f"unexpected {filename}:{field_name} categories: {unexpected}"
            )
    canonical_flags = required_boolean_values(
        reduction_file, "canonical_aligned", is_rank_one
    )

    environment = required_mapping_value(summary, ("environment",), "environment")
    if not isinstance(environment, Mapping):
        raise TypeError("summary.environment must be an object")
    mode = str(required_mapping_value(summary, ("mode",), "mode"))
    if mode not in {"pilot", "production"} or mode not in config:
        raise ValueError(f"invalid numerical run mode in summary: {mode!r}")
    mode_config = config[mode]

    put_text("NumericalRunId", required_mapping_value(summary, ("run_id",), "run_id"))
    put_text("NumericalRunMode", mode)
    put_integer(
        "NumericalSummarySchemaVersion",
        int(required_mapping_value(summary, ("schema_version",), "schema_version")),
    )
    put_integer("NumericalConfigSchemaVersion", int(config["schema_version"]))
    put_integer("NumericalMasterSeed", int(config["master_seed"]))
    put_text(
        "NumericalPythonImplementation",
        required_mapping_value(environment, ("python", "implementation"), "Python implementation"),
    )
    put_text(
        "NumericalPythonVersion",
        required_mapping_value(environment, ("python", "version"), "Python version"),
    )
    for package, macro_suffix in (
        ("numpy", "NumPy"),
        ("scipy", "SciPy"),
        ("cvxpy", "CVXPY"),
    ):
        put_text(
            f"Numerical{macro_suffix}Version",
            required_mapping_value(
                environment, ("packages", package), f"{package} version"
            ),
        )
    put_text("NumericalPrimarySolver", primary_name)
    put_text("NumericalSecondarySolver", secondary_name)
    put_text(
        "NumericalPrimarySolverVersion",
        required_mapping_value(
            environment,
            ("solver_versions", primary_name, "version"),
            "primary solver version",
        ),
    )
    put_text(
        "NumericalSecondarySolverVersion",
        required_mapping_value(
            environment,
            ("solver_versions", secondary_name, "version"),
            "secondary solver version",
        ),
    )
    put_number("NumericalAngleCutoffRad", float(config["angle_cutoff_rad"]))
    put_number(
        "NumericalBoundaryMarginDelta", float(config["boundary_margin_delta"])
    )
    put_number(
        "NumericalTinyQuadraticNegativeTolerance",
        float(config["tiny_quadratic_negative_tolerance"]),
    )

    put_integer("NumericalRadialPrimaryCount", required_count(radial_file, is_primary))
    put_integer(
        "NumericalRadialSecondaryCount", required_count(radial_file, is_secondary)
    )
    put_integer(
        "NumericalGinibreCount",
        required_count(
            random_file,
            lambda row: row.get("ensemble") == "ginibre_hilbert_schmidt",
        ),
    )
    put_integer(
        "NumericalHaarCount",
        required_count(random_file, lambda row: row.get("ensemble") == "haar_pure"),
    )
    put_integer(
        "NumericalConstructionInteriorCount",
        required_count(reconstruction_file, is_interior),
    )
    put_integer(
        "NumericalConstructionBoundaryCount",
        required_count(reconstruction_file, is_boundary),
    )
    put_integer(
        "NumericalConstructionSolverMixtureCount",
        required_count(reconstruction_file, is_solver_mixture),
    )
    put_integer("NumericalSupportTotalCount", required_count(support_file))
    put_integer(
        "NumericalSupportFixedCount", required_count(support_file, is_fixed_support)
    )
    put_integer(
        "NumericalSupportRandomCount", required_count(support_file, is_random_support)
    )
    put_integer(
        "NumericalBSPSanityCount",
        required_count(separability_file, is_bsp_sanity),
    )
    put_integer(
        "NumericalFSPPureSanityCount",
        required_count(separability_file, is_fsp_pure_sanity),
    )
    put_integer(
        "NumericalFSPMixtureSanityCount",
        required_count(separability_file, is_fsp_mixture_sanity),
    )
    put_integer(
        "NumericalFSPSanityCount",
        required_count(separability_file, is_fsp_pure_sanity)
        + required_count(separability_file, is_fsp_mixture_sanity),
    )
    put_integer("NumericalRankOneCount", required_count(reduction_file, is_rank_one))
    put_integer(
        "NumericalCanonicalRankOneCount",
        sum(canonical_flags),
    )
    put_integer(
        "NumericalOneDegenerateCount",
        required_count(reduction_file, is_one_degenerate),
    )
    put_integer(
        "NumericalTwoDegenerateCount",
        required_count(reduction_file, is_two_degenerate),
    )
    put_integer(
        "NumericalThreeDegenerateCount",
        required_count(reduction_file, is_three_degenerate),
    )
    put_integer(
        "NumericalConditioningCount", required_count(reduction_file, is_conditioning)
    )

    primary_radial_statistics = {
        "NumericalRadialPrimaryMaxAbsError": required_statistic(
            radial_file, "radial_abs_error", "maximum", is_primary
        ),
        "NumericalRadialPrimaryPercentileNinetyFiveAbsError": required_statistic(
            radial_file, "radial_abs_error", "p95", is_primary
        ),
        "NumericalRadialPrimaryMaxRelError": required_statistic(
            radial_file, "radial_rel_error", "maximum", is_primary
        ),
        "NumericalRadialPrimaryMaxPrimalResidual": required_statistic(
            radial_file, "maximum_primal_residual", "maximum", is_primary
        ),
        "NumericalRadialPrimaryMaxPSDViolation": required_statistic(
            radial_file, "psd_violation", "maximum", is_primary
        ),
        "NumericalRadialPrimaryMaxTraceResidual": required_statistic(
            radial_file, "trace_residual", "maximum", is_primary
        ),
        "NumericalRadialPrimaryMaxCorrelationResidual": required_statistic(
            radial_file, "correlation_residual", "maximum", is_primary
        ),
    }
    for name, value in primary_radial_statistics.items():
        put_number(name, value)
    put_number(
        "NumericalRadialSecondaryMaxAbsError",
        required_statistic(radial_file, "radial_abs_error", "maximum", is_secondary),
    )
    # Backward-compatible aliases retained for existing manuscript includes.
    put_number(
        "NumericalRadialMaxAbsError",
        primary_radial_statistics["NumericalRadialPrimaryMaxAbsError"],
    )
    put_number(
        "NumericalRadialPercentileNinetyFiveAbsError",
        primary_radial_statistics[
            "NumericalRadialPrimaryPercentileNinetyFiveAbsError"
        ],
    )

    construction_groups: tuple[tuple[str, Predicate | None], ...] = (
        ("Overall", None),
        ("Interior", is_interior),
        ("Boundary", is_boundary),
    )
    construction_metrics = (
        ("PSDViolation", "psd_violation"),
        ("TraceResidual", "trace_abs"),
        ("HermiticityFro", "hermiticity_fro"),
        ("CorrelationResidual", "correlation_residual"),
    )
    for group_name, predicate in construction_groups:
        for metric_name, field_name in construction_metrics:
            put_number(
                f"NumericalConstruction{group_name}Max{metric_name}",
                required_statistic(
                    reconstruction_file, field_name, "maximum", predicate
                ),
            )
            put_number(
                f"NumericalConstruction{group_name}PercentileNinetyFive{metric_name}",
                required_statistic(reconstruction_file, field_name, "p95", predicate),
            )
    put_number(
        "NumericalReconstructionMaxCorrelationResidual",
        max(
            required_statistic(
                reconstruction_file,
                "correlation_residual",
                "maximum",
                is_interior,
            ),
            required_statistic(
                reconstruction_file,
                "correlation_residual",
                "maximum",
                is_boundary,
            ),
        ),
    )

    support_statistics = {
        "NumericalQuantumSupportMaxAbsError": required_statistic(
            support_file, "quantum_abs_error", "maximum"
        ),
        "NumericalQuantumSupportPercentileNinetyFiveAbsError": required_statistic(
            support_file, "quantum_abs_error", "p95"
        ),
        "NumericalQuantumSupportMaxRelError": required_statistic(
            support_file, "quantum_rel_error", "maximum"
        ),
        "NumericalBSPMaxAbsError": required_statistic(
            support_file, "bsp_abs_error", "maximum"
        ),
        "NumericalBSPPercentileNinetyFiveAbsError": required_statistic(
            support_file, "bsp_abs_error", "p95"
        ),
        "NumericalFSPMaxAbsError": required_statistic(
            support_file, "fsp_abs_error", "maximum"
        ),
        "NumericalFSPPercentileNinetyFiveAbsError": required_statistic(
            support_file, "fsp_abs_error", "p95"
        ),
        "NumericalBSPMaxAbsoluteGap": required_abs_statistic(
            support_file, "bsp_gap", "maximum"
        ),
        "NumericalFSPMaxAbsoluteGap": required_abs_statistic(
            support_file, "fsp_gap", "maximum"
        ),
    }
    for name, value in support_statistics.items():
        put_number(name, value)

    fsp_total_starts = required_integer_sum(support_file, "fsp_multistarts")
    fsp_successful_starts = required_integer_sum(
        support_file, "fsp_successful_starts"
    )
    fsp_failed_starts = required_integer_sum(support_file, "fsp_failed_starts")
    if fsp_successful_starts + fsp_failed_starts != fsp_total_starts:
        raise ValueError(
            "FSP successful and failed start totals do not equal the recorded starts"
        )
    raw_best_success = required_boolean_values(
        support_file, "fsp_raw_best_start_success"
    )
    put_integer("NumericalFSPTotalStarts", fsp_total_starts)
    put_integer("NumericalFSPSuccessfulStarts", fsp_successful_starts)
    put_integer("NumericalFSPFailedStarts", fsp_failed_starts)
    put_integer(
        "NumericalFSPRawBestFailedCaseCount",
        sum(not value for value in raw_best_success),
    )

    put_number(
        "NumericalReductionOverallMaxResidual",
        required_statistic(
            reduction_file,
            "maximum_reduction_residual",
            "maximum",
            is_reduction_residual,
        ),
    )
    put_number(
        "NumericalReductionOverallPercentileNinetyFiveResidual",
        required_statistic(
            reduction_file,
            "maximum_reduction_residual",
            "p95",
            is_reduction_residual,
        ),
    )
    put_number(
        "NumericalPermutationTensorRoundtripMaxAbs",
        required_nested_statistic(
            reduction_file,
            "permutation_residuals",
            "tensor_roundtrip_max_abs",
            "maximum",
            is_permutation_case,
        ),
    )
    put_number(
        "NumericalPermutationDensityRoundtripMaxAbs",
        required_nested_statistic(
            reduction_file,
            "permutation_residuals",
            "density_roundtrip_max_abs",
            "maximum",
            is_permutation_case,
        ),
    )
    put_number(
        "NumericalConditioningMaxRoundtripAbs",
        required_statistic(
            reduction_file, "roundtrip_max_abs", "maximum", is_conditioning
        ),
    )
    put_number(
        "NumericalConditioningPercentileNinetyFiveRoundtripAbs",
        required_statistic(
            reduction_file, "roundtrip_max_abs", "p95", is_conditioning
        ),
    )

    random_budgets = required_numeric_values(random_file, "coherence_budget")
    put_number("NumericalRandomStateMaxR", max(random_budgets))
    put_number(
        "NumericalRandomStateMaxRExcess",
        max(max(0.0, value - 4.0) for value in random_budgets),
    )
    put_number(
        "NumericalRandomStateMaxSolverPrimalResidual",
        required_statistic(
            random_file, "solver_maximum_primal_residual", "maximum"
        ),
    )

    all_rows = [row for rows in store.rows.values() for row in rows]
    if not all_rows:
        raise KeyError("cannot generate numerical TeX macros from an empty result store")
    pass_values: list[bool] = []
    for row in all_rows:
        value = row.get("pass")
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"result pass flag is missing or invalid for {row.get('case_id')}: "
                f"{value!r}"
            )
        pass_values.append(bool(value))
    failed_case_count = sum(not value for value in pass_values)
    solver_rows = [
        *selected_rows(radial_file),
        *selected_rows(random_file),
        *selected_rows(reduction_file, is_one_degenerate),
        *selected_rows(reduction_file, is_two_degenerate),
        *selected_rows(reduction_file, is_three_degenerate),
    ]
    solver_statuses: list[str] = []
    for row in solver_rows:
        status = row.get("solver_status")
        if not isinstance(status, str) or not status:
            raise ValueError(
                f"solver status is missing for numerical case {row.get('case_id')}"
            )
        solver_statuses.append(status.lower())
    optimal_count = sum(status == "optimal" for status in solver_statuses)
    optimal_inaccurate_count = sum(
        status == "optimal_inaccurate" for status in solver_statuses
    )
    other_solver_status_count = (
        len(solver_statuses) - optimal_count - optimal_inaccurate_count
    )
    summary_over_tolerance = int(
        required_mapping_value(
            summary,
            ("results", "over_tolerance_count"),
            "over-tolerance count",
        )
    )
    summary_optimal_inaccurate = int(
        required_mapping_value(
            summary,
            ("results", "optimal_inaccurate_count"),
            "optimal-inaccurate count",
        )
    )
    if summary_over_tolerance != failed_case_count:
        raise ValueError(
            "summary over-tolerance count does not match result-row failures"
        )
    if summary_optimal_inaccurate != optimal_inaccurate_count:
        raise ValueError(
            "summary optimal-inaccurate count does not match solver rows"
        )
    put_integer("NumericalTotalCaseCount", len(all_rows))
    put_integer("NumericalPassedCaseCount", sum(pass_values))
    put_integer("NumericalFailedCaseCount", failed_case_count)
    put_integer("NumericalOverToleranceCount", summary_over_tolerance)
    put_integer("NumericalSolverResultCount", len(solver_statuses))
    put_integer("NumericalOptimalCount", optimal_count)
    put_integer("NumericalOptimalInaccurateCount", optimal_inaccurate_count)
    put_integer("NumericalOtherSolverStatusCount", other_solver_status_count)

    tolerance_macros = {
        "transform_abs": "NumericalToleranceTransformAbs",
        "analytic_psd": "NumericalToleranceAnalyticPSD",
        "analytic_trace": "NumericalToleranceAnalyticTrace",
        "analytic_hermiticity": "NumericalToleranceAnalyticHermiticity",
        "analytic_correlation": "NumericalToleranceAnalyticCorrelation",
        "radial_abs": "NumericalToleranceRadialAbs",
        "radial_rel": "NumericalToleranceRadialRel",
        "solver_psd": "NumericalToleranceSolverPSD",
        "solver_trace": "NumericalToleranceSolverTrace",
        "solver_hermiticity": "NumericalToleranceSolverHermiticity",
        "solver_correlation": "NumericalToleranceSolverCorrelation",
        "secondary_solver_radial_abs": "NumericalToleranceSecondaryRadialAbs",
        "quantum_support_abs": "NumericalToleranceQuantumSupportAbs",
        "product_support_gap": "NumericalToleranceProductSupportGap",
        "reduction_abs": "NumericalToleranceReductionAbs",
        "decomposition_weight": "NumericalToleranceDecompositionWeight",
    }
    if set(tolerance_macros) != set(config["tolerances"]):
        raise KeyError("numerical tolerance macro registry does not match config")
    for config_name, macro_name in tolerance_macros.items():
        put_number(macro_name, float(config["tolerances"][config_name]))

    primary_solver = config["solvers"]["primary"]
    secondary_solver = config["solvers"]["secondary"]
    put_integer("NumericalPrimarySolverMaxIterations", int(primary_solver["max_iter"]))
    put_number(
        "NumericalPrimarySolverGapAbsTolerance",
        float(primary_solver["tol_gap_abs"]),
    )
    put_number(
        "NumericalPrimarySolverGapRelTolerance",
        float(primary_solver["tol_gap_rel"]),
    )
    put_number(
        "NumericalPrimarySolverFeasibilityTolerance",
        float(primary_solver["tol_feas"]),
    )
    put_integer(
        "NumericalSecondarySolverMaxIterations", int(secondary_solver["max_iters"])
    )
    put_number(
        "NumericalSecondarySolverAbsTolerance", float(secondary_solver["eps_abs"])
    )
    put_number(
        "NumericalSecondarySolverRelTolerance", float(secondary_solver["eps_rel"])
    )
    if not isinstance(secondary_solver["normalize"], bool):
        raise TypeError("secondary solver normalize parameter must be Boolean")
    put_text(
        "NumericalSecondarySolverNormalize",
        str(secondary_solver["normalize"]).lower(),
    )

    optimization = config["optimization_parameters"]
    put_integer("NumericalFSPFormulaPhaseGrid", int(optimization["fsp_formula_grid"]))
    put_number(
        "NumericalFSPFormulaRefinementXatol",
        float(optimization["fsp_formula_xatol"]),
    )
    put_integer(
        "NumericalFSPFormulaRefinementMaxIterations",
        int(optimization["fsp_formula_maxiter"]),
    )
    put_number(
        "NumericalBSPRefinementXatol",
        float(optimization["bsp_refinement_xatol"]),
    )
    put_integer(
        "NumericalBSPRefinementMaxIterations",
        int(optimization["bsp_refinement_maxiter"]),
    )
    put_number("NumericalFSPFtol", float(optimization["fsp_ftol"]))
    put_number("NumericalFSPGtol", float(optimization["fsp_gtol"]))
    put_integer("NumericalFSPMaxIterations", int(optimization["fsp_maxiter"]))
    put_integer("NumericalFSPMaxLineSearchSteps", int(optimization["fsp_maxls"]))
    put_integer("NumericalBSPPhaseGrid", int(mode_config["bsp_phase_grid"]))
    put_integer("NumericalFSPMultistarts", int(mode_config["fsp_multistarts"]))
    put_integer(
        "NumericalRadialDirectionsPerSetting",
        int(mode_config["radial_directions_per_setting"]),
    )
    put_integer(
        "NumericalConfiguredSecondaryRadialCases",
        int(mode_config["secondary_solver_cases"]),
    )

    conditioning = config["conditioning_parameters"]
    put_number(
        "NumericalConditioningEndpointDistanceMax",
        float(conditioning["endpoint_distance_max"]),
    )
    put_number(
        "NumericalConditioningEndpointDistanceMin",
        float(conditioning["endpoint_distance_min"]),
    )
    put_number(
        "NumericalConditioningRoundtripBoundFactor",
        float(conditioning["roundtrip_bound_factor"]),
    )

    lines = [
        "% Generated from numerical_summary.json and machine-readable CSV files;",
        "% do not edit by hand.",
    ]
    for name, value in macros.items():
        lines.append(rf"\providecommand{{\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def _source_files() -> dict[str, Path]:
    candidates = {
        "driver": Path(__file__).resolve(),
        "config": CONFIG_PATH,
        "core": SRC_DIR / "fixed_measurement_numerics" / "numerics_core.py",
        "optim": SRC_DIR / "fixed_measurement_numerics" / "numerics_optim.py",
        "io": SRC_DIR / "fixed_measurement_numerics" / "numerics_io.py",
        "protocol": REPO_ROOT / "docs" / "numerical_protocol.md",
    }
    missing = [label for label, path in candidates.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing numerical provenance sources: {missing}")
    return candidates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "production"), required=True)
    parser.add_argument("--run-id", default=None, help="optional unique safe run identifier")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="promote artifacts only after a fully validated production run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.promote and args.mode != "production":
        parser.error("--promote is allowed only with --mode production")

    config = load_config()
    seeds = SeedRegistry(int(config["master_seed"]))
    context = nio.create_run(
        data_root=RUN_ROOT,
        canonical_root=SUMMARY_ROOT,
        mode=args.mode,
        seed=int(config["master_seed"]),
        config=config,
        source_files=_source_files(),
        command=[
            Path(sys.executable).name,
            Path(__file__).resolve().relative_to(REPO_ROOT).as_posix(),
            *(argv or sys.argv[1:]),
        ],
        cwd=REPO_ROOT,
        run_id=args.run_id,
    )
    store = ResultStore()
    finalized = False
    try:
        context.write_json("seed_streams.json", seeds.manifest())
        experiment_metadata = _run_all_experiments(config, args.mode, seeds, store)
        store.flush(context)
        result_summary = _summarize_rows(store)
        acceptance = _acceptance(config, args.mode, store, result_summary)
        with context.path("start_manifest.json").open(
            "r", encoding="utf-8-sig"
        ) as handle:
            start_manifest = json.load(handle)
        summary = {
            "schema_version": 1,
            "run_id": context.run_id,
            "mode": args.mode,
            "master_seed": int(config["master_seed"]),
            "config_hash_sha256": context.config_hash,
            "config": config,
            "command": context.command,
            "timestamps": start_manifest["timestamps"],
            "environment": start_manifest["environment"],
            "git": start_manifest["git"],
            "source_hashes": context.source_hashes,
            "experiment_metadata": experiment_metadata,
            "results": result_summary,
            "acceptance": acceptance,
        }
        context.write_json("numerical_summary.json", summary)
        if acceptance["passed"]:
            context.write_text(
                "numerical_results.tex", _summary_tex(summary, store, config)
            )

        if args.mode == "production":
            final_status = "validated" if acceptance["passed"] else "production_failed"
        else:
            final_status = "pilot_complete" if acceptance["passed"] else "pilot_failed"
        context.finalize(
            final_status,
            extra={
                "acceptance": acceptance,
                "optimal_inaccurate_count": result_summary["optimal_inaccurate_count"],
                "over_tolerance_count": result_summary["over_tolerance_count"],
            },
        )
        finalized = True
        if args.promote:
            if acceptance["eligible_for_promotion"]:
                nio.promote_validated_production(context, PROMOTION_MAP)
            else:
                print(
                    "promotion=skipped (production run failed acceptance)",
                    file=sys.stderr,
                )
        print(f"run_id={context.run_id}")
        print(f"run_dir={context.run_dir}")
        print(f"status={final_status}")
        return 0 if acceptance["passed"] else 2
    except BaseException as exc:
        # Preserve every completed case even if a later experiment or output
        # step fails.  Existing artifacts are immutable, so each write is
        # attempted only when the target is still absent.
        try:
            for filename, rows in store.rows.items():
                if context.path(filename).exists():
                    continue
                keys = {str(key) for row in rows for key in row}
                leading = ["case_id", "experiment", "pass", "failure_reason"]
                fieldnames = [key for key in leading if key in keys]
                fieldnames.extend(sorted(keys - set(fieldnames)))
                context.write_csv(
                    filename,
                    rows,
                    fieldnames=fieldnames or leading,
                )
        except Exception:
            pass
        if not finalized:
            try:
                context.finalize(
                    "failed",
                    extra={
                        "exception_type": type(exc).__name__,
                        "exception": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
            except Exception:
                pass
        print(f"run_id={context.run_id}", file=sys.stderr)
        print(f"run_dir={context.run_dir}", file=sys.stderr)
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
