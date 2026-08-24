"""Independent numerical optimizers for the fixed-measurement paper.

This module deliberately works with the physical Hilbert-space ordering
``A tensor B tensor C``.  A rank-three correlation or coefficient tensor has
axes ``(x, y, z)``.  If an eight-component vector is supplied instead, it is
interpreted in the manuscript's *A-fast* order

``(111), (211), (121), (221), (112), (212), (122), (222)``.

The functions here do not use the analytic Klein-sector support formulas.
They are intended to provide independent SDP, spectral, and product-state
cross-checks.  No function writes files.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize, minimize_scalar


Array = np.ndarray
MeasurementPair = tuple[Array, Array]
Measurements = tuple[MeasurementPair, MeasurementPair, MeasurementPair]


SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
PAULIS = (SIGMA_X, SIGMA_Y, SIGMA_Z)
IDENTITY_2 = np.eye(2, dtype=complex)

A_FAST_ORDER = (
    (1, 1, 1),
    (2, 1, 1),
    (1, 2, 1),
    (2, 2, 1),
    (1, 1, 2),
    (2, 1, 2),
    (1, 2, 2),
    (2, 2, 2),
)

BSP_PILOT_GRID = 128
BSP_PRODUCTION_GRID = 512
DEFAULT_FSP_STARTS = 32
DEFAULT_FSP_SEED = 20260713

DEFAULT_SDP_OPTIONS: dict[str, dict[str, Any]] = {
    "CLARABEL": {
        "max_iter": 500,
        "tol_gap_abs": 1.0e-9,
        "tol_gap_rel": 1.0e-9,
        "tol_feas": 1.0e-9,
    },
    "SCS": {
        "max_iters": 100_000,
        "eps_abs": 1.0e-7,
        "eps_rel": 1.0e-7,
        "eps_infeas": 1.0e-7,
        "normalize": True,
        "acceleration_lookback": 10,
    },
}


@dataclass(frozen=True)
class RadialSDPResult:
    """Solver output plus independently recomputed primal diagnostics."""

    solver: str
    solver_options: dict[str, Any]
    status: str
    iterations: int | None
    objective: float | None
    t_value: float | None
    solve_time: float | None
    setup_time: float | None
    direction_norm: float
    trace_residual: float | None
    hermiticity_residual: float | None
    minimum_eigenvalue: float | None
    psd_violation: float | None
    correlation_residual: float | None
    correlation_imaginary_residual: float | None
    maximum_primal_residual: float | None
    correlations: Array | None
    correlation_residuals: Array | None
    rho: Array | None
    error_message: str | None = None


@dataclass(frozen=True)
class BSPCutResult:
    """Best observed product-state value for one bipartition."""

    cut: str
    separated_party: int
    remaining_parties: tuple[int, int]
    value: float
    phase: float
    grid_value: float
    grid_phase: float
    grid_size: int
    candidate_count: int
    successful_refinements: int
    failed_refinements: int
    used_refinement: bool
    two_qubit_eigenvector: Array


@dataclass(frozen=True)
class BSPOptimizationResult:
    """Maximum of the three independently optimized bipartitions."""

    value: float
    winning_cut: str
    grid_size: int
    cuts: tuple[BSPCutResult, ...]


@dataclass(frozen=True)
class FSPStartResult:
    """One L-BFGS-B run in the three local phase variables."""

    start_phases: Array
    phases: Array
    value: float
    success: bool
    status: int
    message: str
    iterations: int | None
    function_evaluations: int | None
    gradient_norm: float | None


@dataclass(frozen=True)
class FSPOptimizationResult:
    """Best observed value across all fully separable multistarts."""

    value: float
    phases: Array
    starts: int
    successful_starts: int
    failed_starts: int
    seed: int | None
    best_start_index: int
    runs: tuple[FSPStartResult, ...]


def as_tensor_222(
    values: Array | Sequence[float],
    *,
    name: str = "tensor",
    imaginary_tolerance: float = 1.0e-12,
) -> Array:
    """Return a real ``(2, 2, 2)`` tensor using explicit A-fast semantics.

    A one-dimensional input must have length eight and is reshaped with
    Fortran ordering, so Alice's index changes fastest.  This explicit choice
    prevents NumPy's default C-order flattening from silently changing the
    manuscript convention.
    """

    array = np.asarray(values)
    if array.shape == (8,):
        array = np.reshape(array, (2, 2, 2), order="F")
    elif array.shape != (2, 2, 2):
        raise ValueError(
            f"{name} must have shape (2, 2, 2) or be an eight-component "
            "A-fast vector; received shape "
            f"{array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite entries.")
    if np.iscomplexobj(array):
        scale = max(1.0, float(np.max(np.abs(array))))
        maximum_imaginary = float(np.max(np.abs(np.imag(array))))
        if maximum_imaginary > imaginary_tolerance * scale:
            raise ValueError(
                f"{name} must be real; maximum imaginary part is "
                f"{maximum_imaginary:.3e}."
            )
        array = np.real(array)
    return np.asarray(array, dtype=float).copy()


def tensor_to_a_fast_vector(values: Array | Sequence[float], *, name: str = "tensor") -> Array:
    """Flatten a real ``(2, 2, 2)`` tensor in the manuscript A-fast order."""

    return np.reshape(as_tensor_222(values, name=name), 8, order="F").copy()


def measurements_from_angles(angles: Sequence[float]) -> Measurements:
    """Construct the adapted-frame pairs ``(X, cos(alpha) X + sin(alpha) Y)``."""

    angle_array = np.asarray(angles, dtype=float)
    if angle_array.shape != (3,) or not np.all(np.isfinite(angle_array)):
        raise ValueError("angles must be a finite three-component sequence.")

    def pair(alpha: float) -> MeasurementPair:
        return (
            SIGMA_X.copy(),
            math.cos(alpha) * SIGMA_X + math.sin(alpha) * SIGMA_Y,
        )

    return tuple(pair(float(alpha)) for alpha in angle_array)  # type: ignore[return-value]


def _validated_hermitian(
    matrix: Array,
    *,
    dimension: int,
    name: str,
    tolerance: float = 1.0e-10,
) -> tuple[Array, float]:
    array = np.asarray(matrix, dtype=complex)
    if array.shape != (dimension, dimension):
        raise ValueError(f"{name} must have shape ({dimension}, {dimension}).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite entries.")
    residual = float(np.linalg.norm(array - array.conj().T, ord="fro"))
    scale = max(1.0, float(np.linalg.norm(array, ord="fro")))
    if residual > tolerance * scale:
        raise ValueError(f"{name} is not Hermitian: residual={residual:.3e}.")
    return 0.5 * (array + array.conj().T), residual


def validate_measurements(
    measurements: Sequence[Sequence[Array]],
    *,
    tolerance: float = 1.0e-9,
) -> Measurements:
    """Validate three pairs of traceless dichotomic qubit observables."""

    if len(measurements) != 3:
        raise ValueError("measurements must contain exactly three local pairs.")
    validated: list[MeasurementPair] = []
    for party, pair in enumerate(measurements):
        if len(pair) != 2:
            raise ValueError(f"measurement pair {party} must contain two observables.")
        local: list[Array] = []
        for setting, observable in enumerate(pair):
            matrix, _ = _validated_hermitian(
                observable,
                dimension=2,
                name=f"measurement[{party}][{setting}]",
                tolerance=tolerance,
            )
            trace_residual = abs(complex(np.trace(matrix)))
            square_residual = float(np.linalg.norm(matrix @ matrix - IDENTITY_2, ord="fro"))
            if trace_residual > tolerance:
                raise ValueError(
                    f"measurement[{party}][{setting}] is not traceless: "
                    f"residual={trace_residual:.3e}."
                )
            if square_residual > tolerance:
                raise ValueError(
                    f"measurement[{party}][{setting}] is not dichotomic: "
                    f"residual={square_residual:.3e}."
                )
            local.append(matrix)
        validated.append((local[0], local[1]))
    return tuple(validated)  # type: ignore[return-value]


def correlator_operators(
    *,
    angles: Sequence[float] | None = None,
    measurements: Sequence[Sequence[Array]] | None = None,
) -> Array:
    """Return ``O[x,y,z] = A_x tensor B_y tensor C_z`` as an array."""

    if (angles is None) == (measurements is None):
        raise ValueError("provide exactly one of angles or measurements.")
    local = validate_measurements(
        measurements_from_angles(angles) if measurements is None else measurements
    )
    operators = np.empty((2, 2, 2, 8, 8), dtype=complex)
    for x_index in range(2):
        for y_index in range(2):
            for z_index in range(2):
                operators[x_index, y_index, z_index] = np.kron(
                    np.kron(local[0][x_index], local[1][y_index]),
                    local[2][z_index],
                )
    return operators


def bell_operator(
    coefficients: Array | Sequence[float],
    angles: Sequence[float] | None = None,
    *,
    measurements: Sequence[Sequence[Array]] | None = None,
) -> Array:
    """Build ``sum_xyz lambda_xyz A_x tensor B_y tensor C_z``.

    ``coefficients`` may be a ``(2,2,2)`` array or an explicit A-fast vector.
    Exactly one of ``angles`` and ``measurements`` must be supplied.
    """

    coeffs = as_tensor_222(coefficients, name="coefficients")
    operators = correlator_operators(angles=angles, measurements=measurements)
    operator = np.einsum("xyz,xyzab->ab", coeffs, operators, optimize=True)
    return 0.5 * (operator + operator.conj().T)


def largest_eigenpair(operator: Array, *, tolerance: float = 1.0e-10) -> tuple[float, Array]:
    """Return the largest eigenvalue and a normalized eigenvector."""

    hermitian, _ = _validated_hermitian(
        operator, dimension=np.asarray(operator).shape[0], name="operator", tolerance=tolerance
    )
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    return float(eigenvalues[-1]), eigenvectors[:, -1].copy()


def quantum_support(operator: Array, *, tolerance: float = 1.0e-10) -> float:
    """Return the fixed-operator quantum support, its maximum eigenvalue."""

    value, _ = largest_eigenpair(operator, tolerance=tolerance)
    return value


def _solver_stat_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _solver_stat_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _empty_radial_result(
    *,
    solver: str,
    solver_options: dict[str, Any],
    status: str,
    direction_norm: float,
    error_message: str | None,
) -> RadialSDPResult:
    return RadialSDPResult(
        solver=solver,
        solver_options=solver_options,
        status=status,
        iterations=None,
        objective=None,
        t_value=None,
        solve_time=None,
        setup_time=None,
        direction_norm=direction_norm,
        trace_residual=None,
        hermiticity_residual=None,
        minimum_eigenvalue=None,
        psd_violation=None,
        correlation_residual=None,
        correlation_imaginary_residual=None,
        maximum_primal_residual=None,
        correlations=None,
        correlation_residuals=None,
        rho=None,
        error_message=error_message,
    )


def solve_radial_sdp(
    direction: Array | Sequence[float],
    *,
    angles: Sequence[float] | None = None,
    measurements: Sequence[Sequence[Array]] | None = None,
    solver: str = "CLARABEL",
    solver_options: Mapping[str, Any] | None = None,
    require_unit_direction: bool = True,
    unit_tolerance: float = 1.0e-10,
    verbose: bool = False,
) -> RadialSDPResult:
    """Solve the 8-by-8 Hermitian radial SDP and independently audit it.

    The optimization is

    ``max t`` subject to ``rho >= 0``, ``Tr(rho)=1``, and
    ``Tr(rho O_xyz)=t direction_xyz`` for all eight correlators.

    CVXPY is used only for the solve.  Every returned residual is recomputed
    from the numerical ``rho`` and ``t`` with NumPy.
    """

    direction_tensor = as_tensor_222(direction, name="direction")
    direction_vector = tensor_to_a_fast_vector(direction_tensor, name="direction")
    direction_norm = float(np.linalg.norm(direction_vector))
    if direction_norm == 0.0:
        raise ValueError("direction must be nonzero.")
    if require_unit_direction and abs(direction_norm - 1.0) > unit_tolerance:
        raise ValueError(
            "direction must be unit normalized in Euclidean norm; "
            f"received norm {direction_norm:.16g}."
        )

    solver_name = str(solver).upper()
    if solver_name not in ("CLARABEL", "SCS"):
        raise ValueError("solver must be CLARABEL or SCS for the radial SDP.")
    if solver_name not in cp.installed_solvers():
        raise RuntimeError(f"CVXPY solver {solver_name} is not installed.")
    options = dict(DEFAULT_SDP_OPTIONS[solver_name])
    if solver_options is not None:
        options.update(dict(solver_options))

    operators = correlator_operators(angles=angles, measurements=measurements)
    rho_variable = cp.Variable((8, 8), hermitian=True, name="rho")
    t_variable = cp.Variable(nonneg=True, name="t")
    constraints: list[cp.Constraint] = [rho_variable >> 0, cp.real(cp.trace(rho_variable)) == 1.0]
    for x_index in range(2):
        for y_index in range(2):
            for z_index in range(2):
                expectation = cp.trace(
                    rho_variable @ operators[x_index, y_index, z_index]
                )
                constraints.append(
                    cp.real(expectation)
                    == t_variable * direction_tensor[x_index, y_index, z_index]
                )
                constraints.append(cp.imag(expectation) == 0.0)

    problem = cp.Problem(cp.Maximize(t_variable), constraints)
    try:
        problem.solve(solver=solver_name, verbose=verbose, **options)
    except cp.error.SolverError as exc:
        return _empty_radial_result(
            solver=solver_name,
            solver_options=options,
            status="solver_error",
            direction_norm=direction_norm,
            error_message=str(exc),
        )

    statistics = problem.solver_stats
    objective = _solver_stat_float(problem.value)
    t_value = _solver_stat_float(t_variable.value)
    if rho_variable.value is None or t_value is None:
        result = _empty_radial_result(
            solver=solver_name,
            solver_options=options,
            status=str(problem.status),
            direction_norm=direction_norm,
            error_message="solver returned no primal density matrix or radial value",
        )
        return RadialSDPResult(
            **{
                **result.__dict__,
                "iterations": _solver_stat_int(statistics.num_iters),
                "objective": objective,
                "solve_time": _solver_stat_float(statistics.solve_time),
                "setup_time": _solver_stat_float(statistics.setup_time),
            }
        )

    rho = np.asarray(rho_variable.value, dtype=complex)
    hermiticity_residual = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    hermitian_part = 0.5 * (rho + rho.conj().T)
    minimum_eigenvalue = float(np.linalg.eigvalsh(hermitian_part)[0])
    psd_violation = max(0.0, -minimum_eigenvalue)
    trace_residual = float(abs(complex(np.trace(rho)) - 1.0))

    correlations_complex = np.empty((2, 2, 2), dtype=complex)
    for x_index in range(2):
        for y_index in range(2):
            for z_index in range(2):
                correlations_complex[x_index, y_index, z_index] = np.trace(
                    rho @ operators[x_index, y_index, z_index]
                )
    targets = t_value * direction_tensor
    residuals = np.abs(correlations_complex - targets)
    correlation_residual = float(np.max(residuals))
    imaginary_residual = float(np.max(np.abs(np.imag(correlations_complex))))
    maximum_primal_residual = max(
        trace_residual,
        hermiticity_residual,
        psd_violation,
        correlation_residual,
    )

    return RadialSDPResult(
        solver=solver_name,
        solver_options=options,
        status=str(problem.status),
        iterations=_solver_stat_int(statistics.num_iters),
        objective=objective,
        t_value=t_value,
        solve_time=_solver_stat_float(statistics.solve_time),
        setup_time=_solver_stat_float(statistics.setup_time),
        direction_norm=direction_norm,
        trace_residual=trace_residual,
        hermiticity_residual=hermiticity_residual,
        minimum_eigenvalue=minimum_eigenvalue,
        psd_violation=psd_violation,
        correlation_residual=correlation_residual,
        correlation_imaginary_residual=imaginary_residual,
        maximum_primal_residual=maximum_primal_residual,
        correlations=np.real(correlations_complex),
        correlation_residuals=residuals,
        rho=rho,
        error_message=None,
    )


def solve_radial_sdp_crosscheck(
    direction: Array | Sequence[float],
    *,
    angles: Sequence[float] | None = None,
    measurements: Sequence[Sequence[Array]] | None = None,
    primary_options: Mapping[str, Any] | None = None,
    scs_options: Mapping[str, Any] | None = None,
    require_unit_direction: bool = True,
    unit_tolerance: float = 1.0e-10,
) -> dict[str, RadialSDPResult]:
    """Run the same radial SDP with CLARABEL and the SCS cross-check."""

    common = {
        "angles": angles,
        "measurements": measurements,
        "require_unit_direction": require_unit_direction,
        "unit_tolerance": unit_tolerance,
    }
    return {
        "CLARABEL": solve_radial_sdp(
            direction,
            solver="CLARABEL",
            solver_options=primary_options,
            **common,
        ),
        "SCS": solve_radial_sdp(
            direction,
            solver="SCS",
            solver_options=scs_options,
            **common,
        ),
    }


def observable_bloch_vector(observable: Array, *, tolerance: float = 1.0e-10) -> Array:
    """Extract the real Bloch vector of a traceless Hermitian qubit operator."""

    matrix, _ = _validated_hermitian(
        observable, dimension=2, name="observable", tolerance=tolerance
    )
    trace_residual = abs(complex(np.trace(matrix)))
    if trace_residual > tolerance:
        raise ValueError(f"observable is not traceless: residual={trace_residual:.3e}.")
    vector = np.array(
        [0.5 * np.trace(matrix @ pauli).real for pauli in PAULIS], dtype=float
    )
    if float(np.linalg.norm(vector)) <= tolerance:
        raise ValueError("observable has a vanishing Bloch vector.")
    return vector


def measurement_plane_basis(
    pair: Sequence[Array], *, degeneracy_tolerance: float = 1.0e-10
) -> tuple[Array, Array]:
    """Return an oriented orthonormal Bloch basis for a measurement plane."""

    if len(pair) != 2:
        raise ValueError("a local measurement pair must contain two observables.")
    first = observable_bloch_vector(pair[0])
    second = observable_bloch_vector(pair[1])
    first /= np.linalg.norm(first)
    orthogonal = second - float(np.dot(second, first)) * first
    orthogonal_norm = float(np.linalg.norm(orthogonal))
    if orthogonal_norm <= degeneracy_tolerance:
        raise ValueError("the local measurement pair is degenerate.")
    return first, orthogonal / orthogonal_norm


def planar_qubit_state(phase: float, basis: tuple[Array, Array]) -> Array:
    """Return the pure qubit density matrix at one in-plane Bloch phase."""

    first, second = basis
    vector = math.cos(float(phase)) * first + math.sin(float(phase)) * second
    state = 0.5 * IDENTITY_2.copy()
    for coefficient, pauli in zip(vector, PAULIS):
        state += 0.5 * float(coefficient) * pauli
    return 0.5 * (state + state.conj().T)


def planar_qubit_state_derivative(phase: float, basis: tuple[Array, Array]) -> Array:
    """Derivative of :func:`planar_qubit_state` with respect to its phase."""

    first, second = basis
    vector = -math.sin(float(phase)) * first + math.cos(float(phase)) * second
    derivative = np.zeros((2, 2), dtype=complex)
    for coefficient, pauli in zip(vector, PAULIS):
        derivative += 0.5 * float(coefficient) * pauli
    return derivative


def permute_operator_parties(operator: Array, party_order: Sequence[int]) -> Array:
    """Permute row and column subsystems of an A-tensor-B-tensor-C operator."""

    hermitian, _ = _validated_hermitian(operator, dimension=8, name="operator")
    order = tuple(int(index) for index in party_order)
    if sorted(order) != [0, 1, 2]:
        raise ValueError("party_order must be a permutation of (0, 1, 2).")
    tensor = np.reshape(hermitian, (2, 2, 2, 2, 2, 2))
    axes = order + tuple(index + 3 for index in order)
    return np.transpose(tensor, axes).reshape(8, 8)


def effective_two_qubit_operator(
    operator: Array,
    single_qubit_state: Array,
    separated_party: int,
) -> tuple[Array, tuple[int, int]]:
    """Contract a fixed single-qubit state out of a tripartite operator."""

    if separated_party not in (0, 1, 2):
        raise ValueError("separated_party must be 0 (A), 1 (B), or 2 (C).")
    state, _ = _validated_hermitian(
        single_qubit_state, dimension=2, name="single_qubit_state"
    )
    remaining = tuple(index for index in range(3) if index != separated_party)
    order = (separated_party,) + remaining
    permuted = permute_operator_parties(operator, order)
    blocks = np.reshape(permuted, (2, 4, 2, 4))
    effective = _effective_operator_from_blocks(blocks, state)
    return effective, remaining  # type: ignore[return-value]


def _effective_operator_from_blocks(blocks: Array, single_qubit_state: Array) -> Array:
    """Contract pre-permuted ``(2,4,2,4)`` operator blocks."""

    effective = np.einsum(
        "ij,jmin->mn", single_qubit_state, blocks, optimize=True
    )
    return 0.5 * (effective + effective.conj().T)


def _periodic_local_maxima_indices(values: Array, *, tolerance: float = 1.0e-13) -> Array:
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("periodic samples must be a nonempty one-dimensional array.")
    if float(np.max(samples) - np.min(samples)) <= tolerance:
        return np.array([int(np.argmax(samples))], dtype=int)
    previous = np.roll(samples, 1)
    following = np.roll(samples, -1)
    candidates = np.flatnonzero(
        (samples >= previous - tolerance) & (samples >= following - tolerance)
    )
    if candidates.size == 0:
        return np.array([int(np.argmax(samples))], dtype=int)
    return candidates


def optimize_bsp_product_states(
    operator: Array,
    measurements: Sequence[Sequence[Array]],
    *,
    grid_size: int = BSP_PILOT_GRID,
    refine: bool = True,
    refinement_xatol: float = 1.0e-12,
    refinement_maxiter: int = 500,
) -> BSPOptimizationResult:
    """Independently maximize over pure states product across each cut.

    The separated qubit is parameterized by one Bloch phase in its local
    measurement plane.  This restriction is lossless here because the Bell
    operator contains only observables in that plane.  At fixed phase the
    remaining two-qubit state is optimized exactly by the largest eigenvalue
    of its effective Bell operator.
    """

    bell, _ = _validated_hermitian(operator, dimension=8, name="operator")
    local = validate_measurements(measurements)
    if int(grid_size) != grid_size or grid_size < 8:
        raise ValueError("grid_size must be an integer of at least 8.")
    grid_size = int(grid_size)
    bases = tuple(measurement_plane_basis(pair) for pair in local)
    phases = np.linspace(0.0, 2.0 * math.pi, grid_size, endpoint=False)
    step = 2.0 * math.pi / grid_size
    cut_specs = (("A|BC", 0), ("AC|B", 1), ("AB|C", 2))
    cut_results: list[BSPCutResult] = []

    for cut_name, separated_party in cut_specs:
        basis = bases[separated_party]
        remaining_parties = tuple(
            index for index in range(3) if index != separated_party
        )
        party_order = (separated_party,) + remaining_parties
        permuted = permute_operator_parties(bell, party_order)
        blocks = np.reshape(permuted, (2, 4, 2, 4))

        def value_at_phase(phase: float) -> float:
            state = planar_qubit_state(float(phase), basis)
            effective = _effective_operator_from_blocks(blocks, state)
            return quantum_support(effective)

        grid_values = np.array([value_at_phase(float(phase)) for phase in phases])
        grid_index = int(np.argmax(grid_values))
        grid_value = float(grid_values[grid_index])
        grid_phase = float(phases[grid_index])
        best_value = grid_value
        best_phase = grid_phase
        used_refinement = False
        successful_refinements = 0
        failed_refinements = 0
        candidate_indices = _periodic_local_maxima_indices(grid_values)

        if refine:
            for index in candidate_indices:
                center = float(phases[index])
                result = minimize_scalar(
                    lambda phase: -value_at_phase(float(phase)),
                    method="bounded",
                    bounds=(center - step, center + step),
                    options={"xatol": refinement_xatol, "maxiter": refinement_maxiter},
                )
                if result.success and math.isfinite(float(result.fun)):
                    successful_refinements += 1
                    candidate_value = -float(result.fun)
                    if candidate_value > best_value:
                        best_value = candidate_value
                        best_phase = float(result.x) % (2.0 * math.pi)
                        used_refinement = True
                else:
                    failed_refinements += 1

        final_state = planar_qubit_state(best_phase, basis)
        final_effective = _effective_operator_from_blocks(blocks, final_state)
        final_value, final_vector = largest_eigenpair(final_effective)
        cut_results.append(
            BSPCutResult(
                cut=cut_name,
                separated_party=separated_party,
                remaining_parties=remaining_parties,
                value=final_value,
                phase=best_phase,
                grid_value=grid_value,
                grid_phase=grid_phase,
                grid_size=grid_size,
                candidate_count=int(candidate_indices.size),
                successful_refinements=successful_refinements,
                failed_refinements=failed_refinements,
                used_refinement=used_refinement,
                two_qubit_eigenvector=final_vector,
            )
        )

    winning_index = int(np.argmax([result.value for result in cut_results]))
    winner = cut_results[winning_index]
    return BSPOptimizationResult(
        value=winner.value,
        winning_cut=winner.cut,
        grid_size=grid_size,
        cuts=tuple(cut_results),
    )


def product_state_expectation(
    operator: Array,
    phases: Sequence[float],
    plane_bases: Sequence[tuple[Array, Array]],
) -> float:
    """Evaluate a three-qubit in-plane pure product state."""

    bell, _ = _validated_hermitian(operator, dimension=8, name="operator")
    phase_array = np.asarray(phases, dtype=float)
    if phase_array.shape != (3,) or not np.all(np.isfinite(phase_array)):
        raise ValueError("phases must be a finite three-component sequence.")
    if len(plane_bases) != 3:
        raise ValueError("plane_bases must contain one basis per party.")
    states = [
        planar_qubit_state(float(phase_array[index]), plane_bases[index])
        for index in range(3)
    ]
    product = np.kron(np.kron(states[0], states[1]), states[2])
    return float(np.trace(product @ bell).real)


def _product_value_and_gradient(
    operator: Array,
    phases: Array,
    plane_bases: Sequence[tuple[Array, Array]],
) -> tuple[float, Array]:
    states = [
        planar_qubit_state(float(phases[index]), plane_bases[index])
        for index in range(3)
    ]
    derivatives = [
        planar_qubit_state_derivative(float(phases[index]), plane_bases[index])
        for index in range(3)
    ]
    product = np.kron(np.kron(states[0], states[1]), states[2])
    value = float(np.trace(product @ operator).real)
    gradient = np.empty(3, dtype=float)
    for party in range(3):
        factors = list(states)
        factors[party] = derivatives[party]
        derivative_product = np.kron(np.kron(factors[0], factors[1]), factors[2])
        gradient[party] = float(np.trace(derivative_product @ operator).real)
    return value, gradient


def optimize_fsp_product_states(
    operator: Array,
    measurements: Sequence[Sequence[Array]],
    *,
    starts: int = DEFAULT_FSP_STARTS,
    rng: np.random.Generator | None = None,
    seed: int = DEFAULT_FSP_SEED,
    include_zero_start: bool = True,
    ftol: float = 1.0e-13,
    gtol: float = 1.0e-10,
    maxiter: int = 2_000,
    maxls: int = 40,
) -> FSPOptimizationResult:
    """Independently maximize over three local in-plane pure-state phases.

    Each start uses bounded L-BFGS-B with an analytic gradient.  This is a
    multistart nonconvex lower-bound computation, not a rigorous upper bound.
    All start results, including failures, are returned to the caller.
    """

    bell, _ = _validated_hermitian(operator, dimension=8, name="operator")
    local = validate_measurements(measurements)
    if int(starts) != starts or starts < 1:
        raise ValueError("starts must be a positive integer.")
    starts = int(starts)
    if rng is None:
        local_rng = np.random.default_rng(seed)
        recorded_seed: int | None = int(seed)
    else:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")
        local_rng = rng
        recorded_seed = None
    bases = tuple(measurement_plane_basis(pair) for pair in local)
    start_points = local_rng.uniform(0.0, 2.0 * math.pi, size=(starts, 3))
    if include_zero_start:
        start_points[0] = 0.0
    bounds = [(0.0, 2.0 * math.pi)] * 3
    runs: list[FSPStartResult] = []

    for start_point in start_points:
        def objective(phases: Array) -> tuple[float, Array]:
            value, gradient = _product_value_and_gradient(bell, phases, bases)
            return -value, -gradient

        result = minimize(
            objective,
            np.asarray(start_point, dtype=float),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "ftol": ftol,
                "gtol": gtol,
                "maxiter": maxiter,
                "maxls": maxls,
            },
        )
        final_phases = np.mod(np.asarray(result.x, dtype=float), 2.0 * math.pi)
        final_value, final_gradient = _product_value_and_gradient(
            bell, final_phases, bases
        )
        runs.append(
            FSPStartResult(
                start_phases=np.asarray(start_point, dtype=float).copy(),
                phases=final_phases.copy(),
                value=final_value,
                success=bool(result.success),
                status=int(result.status),
                message=str(result.message),
                iterations=_solver_stat_int(getattr(result, "nit", None)),
                function_evaluations=_solver_stat_int(getattr(result, "nfev", None)),
                gradient_norm=float(np.linalg.norm(final_gradient)),
            )
        )

    finite_indices = [index for index, run in enumerate(runs) if math.isfinite(run.value)]
    if not finite_indices:
        raise RuntimeError("all FSP multistart optimizations returned non-finite values.")
    best_index = max(finite_indices, key=lambda index: runs[index].value)
    best = runs[best_index]
    successful = sum(run.success for run in runs)
    return FSPOptimizationResult(
        value=best.value,
        phases=best.phases.copy(),
        starts=starts,
        successful_starts=int(successful),
        failed_starts=starts - int(successful),
        seed=recorded_seed,
        best_start_index=best_index,
        runs=tuple(runs),
    )


def _smoke_test() -> None:
    """Run small in-memory checks; this function never writes output files."""

    import json

    angles = (math.pi / 2.0,) * 3
    measurements = measurements_from_angles(angles)

    vector = np.arange(1.0, 9.0)
    if not np.array_equal(tensor_to_a_fast_vector(as_tensor_222(vector)), vector):
        raise AssertionError("A-fast tensor/vector round trip failed.")

    chsh = np.zeros((2, 2, 2), dtype=float)
    chsh[0, 0, 0] = 1.0
    chsh[0, 1, 0] = 1.0
    chsh[1, 0, 0] = 1.0
    chsh[1, 1, 0] = -1.0
    chsh_operator = bell_operator(chsh, measurements=measurements)
    q_value = quantum_support(chsh_operator)
    bsp = optimize_bsp_product_states(
        chsh_operator, measurements, grid_size=32, refine=True
    )
    fsp = optimize_fsp_product_states(
        chsh_operator, measurements, starts=12, seed=314159
    )
    expected_q_bsp = 2.0 * math.sqrt(2.0)
    expected_fsp = math.sqrt(2.0)
    if abs(q_value - expected_q_bsp) > 1.0e-9:
        raise AssertionError("CHSH quantum-support smoke test failed.")
    if abs(bsp.value - expected_q_bsp) > 1.0e-8:
        raise AssertionError("CHSH BSP smoke test failed.")
    if abs(fsp.value - expected_fsp) > 1.0e-8:
        raise AssertionError("CHSH FSP smoke test failed.")

    radial_direction = np.zeros((2, 2, 2), dtype=float)
    radial_direction[0, 0, 0] = 1.0
    radial = solve_radial_sdp_crosscheck(radial_direction, angles=angles)
    for solver_name, result in radial.items():
        if result.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise AssertionError(f"{solver_name} radial smoke test status: {result.status}")
        if result.t_value is None or abs(result.t_value - 1.0) > 2.0e-6:
            raise AssertionError(f"{solver_name} radial smoke test value failed.")

    print(
        json.dumps(
            {
                "a_fast_round_trip": "pass",
                "chsh_quantum_support": q_value,
                "chsh_bsp_support": bsp.value,
                "chsh_fsp_support": fsp.value,
                "radial": {
                    solver: {
                        "status": result.status,
                        "t": result.t_value,
                        "iterations": result.iterations,
                        "max_primal_residual": result.maximum_primal_residual,
                    }
                    for solver, result in radial.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _smoke_test()
