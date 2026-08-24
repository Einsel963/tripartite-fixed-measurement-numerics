"""Analytic maps and constructive states used by the numerical checks.

Physical operators use ``A tensor B tensor C``. Correlation vectors are
Alice-fast, coordinate Kronecker products use ``C tensor B tensor A``, and the
Klein-sector order is ``(++),(+-),(-+),(--)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


I2: ComplexArray = np.eye(2, dtype=np.complex128)
X: ComplexArray = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y: ComplexArray = np.array(
    [[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128
)
Z: ComplexArray = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
TRANSVERSE_PAULIS: tuple[ComplexArray, ComplexArray] = (X, Y)

# Zero-based tensor indices in the manuscript's Alice-fastest vector order.
A_FASTEST_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)

# The order is (++), (+-), (-+), (--): epsilon outer, eta inner.
SECTOR_SIGNS: tuple[tuple[int, int], ...] = (
    (+1, +1),
    (+1, -1),
    (-1, +1),
    (-1, -1),
)
SECTOR_TO_INDEX = {sector: index for index, sector in enumerate(SECTOR_SIGNS)}

H4: RealArray = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)


def _as_real_vector(values: ArrayLike, size: int, name: str) -> RealArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value.")
    return array


def _as_complex_vector(values: ArrayLike, size: int, name: str) -> ComplexArray:
    array = np.asarray(values, dtype=np.complex128)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array.real)) or not np.all(np.isfinite(array.imag)):
        raise ValueError(f"{name} contains a non-finite value.")
    return array


def _as_density(matrix: ArrayLike, dimension: int, name: str = "rho") -> ComplexArray:
    array = np.asarray(matrix, dtype=np.complex128)
    if array.shape != (dimension, dimension):
        raise ValueError(
            f"{name} must have shape ({dimension}, {dimension}), got {array.shape}."
        )
    return array


def _validate_sign(sign: int, name: str = "sign") -> int:
    value = int(sign)
    if value not in (-1, +1):
        raise ValueError(f"{name} must be +1 or -1, got {sign!r}.")
    return value


def vectorize_afast(tensor: ArrayLike) -> RealArray:
    array = np.asarray(tensor, dtype=np.float64)
    if array.shape != (2, 2, 2):
        raise ValueError(f"tensor must have shape (2, 2, 2), got {array.shape}.")
    return np.asarray(array.reshape(8, order="F"), dtype=np.float64)


def unvectorize_afast(vector: ArrayLike) -> RealArray:
    values = _as_real_vector(vector, 8, "vector")
    return np.asarray(values.reshape((2, 2, 2), order="F"), dtype=np.float64)


def vectorize_slice_afast(matrix: ArrayLike) -> RealArray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (2, 2):
        raise ValueError(f"matrix must have shape (2, 2), got {array.shape}.")
    return np.asarray(array.reshape(4, order="F"), dtype=np.float64)


def unvectorize_slice_afast(vector: ArrayLike) -> RealArray:
    values = _as_real_vector(vector, 4, "slice vector")
    return np.asarray(values.reshape((2, 2), order="F"), dtype=np.float64)


def local_L(alpha: float) -> RealArray:
    return np.array(
        [[1.0, 0.0], [np.cos(alpha), np.sin(alpha)]], dtype=np.float64
    )


def local_K(alpha: float, singular_tolerance: float = 1.0e-14) -> RealArray:
    sine = float(np.sin(alpha))
    if abs(sine) <= singular_tolerance:
        raise ValueError(
            "The local measurement pair is degenerate; inverse whitening is "
            "undefined. Apply raw-coordinate consistency and reduce dimension."
        )
    cosine = float(np.cos(alpha))
    return np.array([[1.0, 0.0], [-cosine / sine, 1.0 / sine]])


def lambda_matrix(angles: Sequence[float]) -> RealArray:
    if len(angles) != 3:
        raise ValueError("angles must contain (alpha_A, alpha_B, alpha_C).")
    l_a, l_b, l_c = (local_L(float(angle)) for angle in angles)
    return np.kron(l_c, np.kron(l_b, l_a))


def k_matrix(
    angles: Sequence[float], singular_tolerance: float = 1.0e-14
) -> RealArray:
    if len(angles) != 3:
        raise ValueError("angles must contain (alpha_A, alpha_B, alpha_C).")
    k_a, k_b, k_c = (
        local_K(float(angle), singular_tolerance) for angle in angles
    )
    return np.kron(k_c, np.kron(k_b, k_a))


def coordinate_condition_numbers(angles: Sequence[float]) -> dict[str, float]:
    if len(angles) != 3:
        raise ValueError("angles must contain (alpha_A, alpha_B, alpha_C).")
    local = [float(np.linalg.cond(local_L(float(angle)))) for angle in angles]
    global_condition = float(np.linalg.cond(lambda_matrix(angles)))
    return {
        "local_A": local[0],
        "local_B": local[1],
        "local_C": local[2],
        "global": global_condition,
    }


def gamma_from_w(w: ArrayLike, angles: Sequence[float]) -> RealArray:
    return lambda_matrix(angles) @ _as_real_vector(w, 8, "w")


def w_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    singular_tolerance: float = 1.0e-14,
) -> RealArray:
    return k_matrix(angles, singular_tolerance) @ _as_real_vector(
        gamma, 8, "gamma"
    )


def local_measurement_pair(alpha: float) -> tuple[ComplexArray, ComplexArray]:
    second = np.cos(alpha) * X + np.sin(alpha) * Y
    return X.copy(), np.asarray(second, dtype=np.complex128)


def measurement_setting(
    angles: Sequence[float | None],
    degenerate_signs: Sequence[int | None] | None = None,
) -> tuple[tuple[ComplexArray, ComplexArray], ...]:
    if len(angles) != 3:
        raise ValueError("angles must contain three entries in (A,B,C) order.")
    if degenerate_signs is None:
        degenerate_signs = (None, None, None)
    if len(degenerate_signs) != 3:
        raise ValueError("degenerate_signs must contain three entries.")
    pairs: list[tuple[ComplexArray, ComplexArray]] = []
    for party, (angle, sign) in enumerate(zip(angles, degenerate_signs)):
        if sign is None:
            if angle is None:
                raise ValueError(f"Nondegenerate party {party} needs an angle.")
            pairs.append(local_measurement_pair(float(angle)))
        else:
            s = _validate_sign(sign, f"degenerate_signs[{party}]")
            pairs.append((X.copy(), np.asarray(s * X, dtype=np.complex128)))
    return tuple(pairs)


def full_correlation_operators(
    measurements: Sequence[Sequence[ArrayLike]],
) -> ComplexArray:
    if len(measurements) != 3 or any(len(pair) != 2 for pair in measurements):
        raise ValueError("measurements must be three pairs of two operators.")
    ops = np.empty((2, 2, 2, 8, 8), dtype=np.complex128)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                a = np.asarray(measurements[0][x], dtype=np.complex128)
                b = np.asarray(measurements[1][y], dtype=np.complex128)
                c = np.asarray(measurements[2][z], dtype=np.complex128)
                ops[x, y, z] = np.kron(a, np.kron(b, c))
    return ops


def orthogonal_correlation_operators() -> ComplexArray:
    return full_correlation_operators(
        (TRANSVERSE_PAULIS, TRANSVERSE_PAULIS, TRANSVERSE_PAULIS)
    )


def correlations_from_state(
    rho: ArrayLike,
    measurements: Sequence[Sequence[ArrayLike]],
    imaginary_tolerance: float = 1.0e-10,
) -> RealArray:
    state = _as_density(rho, 8)
    ops = full_correlation_operators(measurements)
    tensor = np.empty((2, 2, 2), dtype=np.float64)
    for x, y, z in A_FASTEST_TRIPLES:
        value = np.trace(state @ ops[x, y, z])
        if abs(value.imag) > imaginary_tolerance:
            raise ValueError(
                f"Correlation ({x},{y},{z}) has imaginary part {value.imag}."
            )
        tensor[x, y, z] = float(value.real)
    return vectorize_afast(tensor)


def orthogonal_correlations_from_state(rho: ArrayLike) -> RealArray:
    return correlations_from_state(
        rho, (TRANSVERSE_PAULIS, TRANSVERSE_PAULIS, TRANSVERSE_PAULIS)
    )


def bell_operator(
    coefficients: ArrayLike, measurements: Sequence[Sequence[ArrayLike]]
) -> ComplexArray:
    lambdas = unvectorize_afast(_as_real_vector(coefficients, 8, "coefficients"))
    ops = full_correlation_operators(measurements)
    result = np.zeros((8, 8), dtype=np.complex128)
    for x, y, z in A_FASTEST_TRIPLES:
        result += lambdas[x, y, z] * ops[x, y, z]
    return result


def bell_sector_responses(
    coefficients: ArrayLike, angles: Sequence[float]
) -> ComplexArray:
    lambdas = _as_real_vector(coefficients, 8, "coefficients")
    transformed = lambda_matrix(angles).T @ lambdas
    return np.asarray(A_SECTORS @ transformed, dtype=np.complex128)


def quantum_support_from_beta(beta: ArrayLike) -> float:
    values = _as_complex_vector(beta, 4, "beta")
    return float(np.max(np.abs(values)))


def bsp_support_from_beta(beta: ArrayLike) -> float:
    values = np.sort(np.abs(_as_complex_vector(beta, 4, "beta")))[::-1]
    return float(0.5 * (values[0] + values[1]))


def fixed_partition_supports_from_beta(beta: ArrayLike) -> dict[str, float]:
    values = np.abs(_as_complex_vector(beta, 4, "beta"))
    return {
        "AB|C": float(0.5 * max(values[0] + values[1], values[2] + values[3])),
        "AC|B": float(0.5 * max(values[0] + values[2], values[1] + values[3])),
        "A|BC": float(0.5 * max(values[0] + values[3], values[1] + values[2])),
    }


def fsp_support_two_phase_objective(
    beta: ArrayLike, phi_b: ArrayLike, phi_c: ArrayLike
) -> RealArray:
    values = _as_complex_vector(beta, 4, "beta")
    b = np.asarray(phi_b, dtype=np.float64)
    c = np.asarray(phi_c, dtype=np.float64)
    total = np.zeros(np.broadcast_shapes(b.shape, c.shape), dtype=np.complex128)
    b_broadcast = np.broadcast_to(b, total.shape)
    c_broadcast = np.broadcast_to(c, total.shape)
    for value, (epsilon, eta) in zip(values, SECTOR_SIGNS):
        total += np.conj(value) * np.exp(
            1.0j * (epsilon * b_broadcast + eta * c_broadcast)
        )
    return np.asarray(0.25 * np.abs(total), dtype=np.float64)


def fsp_support_single_phase_objective(
    beta: ArrayLike, phi_c: ArrayLike
) -> RealArray:
    values = _as_complex_vector(beta, 4, "beta")
    c = np.asarray(phi_c, dtype=np.float64)
    a_value = np.conj(values[0]) * np.exp(1.0j * c) + np.conj(
        values[1]
    ) * np.exp(-1.0j * c)
    b_value = np.conj(values[2]) * np.exp(1.0j * c) + np.conj(
        values[3]
    ) * np.exp(-1.0j * c)
    return np.asarray(0.25 * (np.abs(a_value) + np.abs(b_value)), dtype=np.float64)


def sector_uv(epsilon: int, eta: int) -> tuple[RealArray, RealArray]:
    eps = _validate_sign(epsilon, "epsilon")
    et = _validate_sign(eta, "eta")
    u = np.array(
        [1.0, 0.0, 0.0, -eps, 0.0, -et, -eps * et, 0.0],
        dtype=np.float64,
    )
    v = np.array(
        [0.0, 1.0, eps, 0.0, et, 0.0, 0.0, -eps * et],
        dtype=np.float64,
    )
    return u, v


def all_sector_uv() -> tuple[RealArray, RealArray]:
    uv = [sector_uv(epsilon, eta) for epsilon, eta in SECTOR_SIGNS]
    return np.stack([pair[0] for pair in uv]), np.stack([pair[1] for pair in uv])


U_SECTORS, V_SECTORS = all_sector_uv()
Q_SECTORS: RealArray = np.einsum(
    "si,sj->sij", U_SECTORS, U_SECTORS
) + np.einsum("si,sj->sij", V_SECTORS, V_SECTORS)
A_SECTORS: ComplexArray = U_SECTORS + 1.0j * V_SECTORS


def zeta_from_w(w: ArrayLike) -> ComplexArray:
    values = _as_real_vector(w, 8, "w")
    # Ordinary transpose pairing a^T w; do not replace with np.vdot.
    return np.asarray(A_SECTORS @ values, dtype=np.complex128)


def w_from_zeta(zeta: ArrayLike) -> RealArray:
    values = _as_complex_vector(zeta, 4, "zeta")
    return np.asarray(
        0.25 * (U_SECTORS.T @ values.real + V_SECTORS.T @ values.imag),
        dtype=np.float64,
    )


def pulled_back_forms(
    angles: Sequence[float], singular_tolerance: float = 1.0e-14
) -> RealArray:
    k = k_matrix(angles, singular_tolerance)
    return np.stack([k.T @ q @ k for q in Q_SECTORS])


def gamma_sector_coefficients(
    angles: Sequence[float], singular_tolerance: float = 1.0e-14
) -> ComplexArray:
    k = k_matrix(angles, singular_tolerance)
    return np.asarray(A_SECTORS @ k, dtype=np.complex128)


def zeta_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    singular_tolerance: float = 1.0e-14,
) -> ComplexArray:
    values = _as_real_vector(gamma, 8, "gamma")
    return gamma_sector_coefficients(angles, singular_tolerance) @ values


def sector_radii_from_w(w: ArrayLike) -> RealArray:
    return np.asarray(np.abs(zeta_from_w(w)), dtype=np.float64)


def sector_radii_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    singular_tolerance: float = 1.0e-14,
) -> RealArray:
    return np.asarray(
        np.abs(zeta_from_gamma(gamma, angles, singular_tolerance)),
        dtype=np.float64,
    )


def coherence_budget_from_w(w: ArrayLike) -> float:
    return float(np.sum(sector_radii_from_w(w)))


def coherence_budget_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    singular_tolerance: float = 1.0e-14,
) -> float:
    return float(
        np.sum(sector_radii_from_gamma(gamma, angles, singular_tolerance))
    )


def quadratic_sector_values_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    singular_tolerance: float = 1.0e-14,
) -> RealArray:
    values = _as_real_vector(gamma, 8, "gamma")
    forms = pulled_back_forms(angles, singular_tolerance)
    return np.asarray([values @ form @ values for form in forms])


def sector_basis_indices(epsilon: int, eta: int) -> tuple[int, int]:
    eps = _validate_sign(epsilon, "epsilon")
    et = _validate_sign(eta, "eta")
    b = 0 if eps == +1 else 1
    c = 0 if et == +1 else 1
    e0 = 2 * b + c  # |0,b,c>
    e1 = 4 + 2 * (1 - b) + (1 - c)  # |1,1-b,1-c>
    return e0, e1


def zeta_from_density(rho: ArrayLike) -> ComplexArray:
    state = _as_density(rho, 8)
    values = []
    for epsilon, eta in SECTOR_SIGNS:
        e0, e1 = sector_basis_indices(epsilon, eta)
        values.append(8.0 * state[e1, e0])
    return np.asarray(values, dtype=np.complex128)


def density_residuals(rho: ArrayLike) -> dict[str, float]:
    state = np.asarray(rho, dtype=np.complex128)
    if state.ndim != 2 or state.shape[0] != state.shape[1]:
        raise ValueError("rho must be a square matrix.")
    hermitian_part = 0.5 * (state + state.conj().T)
    eigenvalues = np.linalg.eigvalsh(hermitian_part)
    return {
        "hermiticity_fro": float(np.linalg.norm(state - state.conj().T)),
        "trace_abs": float(abs(np.trace(state) - 1.0)),
        "min_eigenvalue": float(np.min(eigenvalues)),
        "psd_violation": float(max(0.0, -np.min(eigenvalues))),
    }


@dataclass
class RhoRedConstruction:
    rho: ComplexArray
    w: RealArray
    zeta: ComplexArray
    radii: RealArray
    budget: float
    delta: RealArray
    d: RealArray
    q_ab: float
    q_ac: float
    q_bc: float


def construct_rho_red_from_w(
    w: ArrayLike,
    delta: ArrayLike | None = None,
    budget_tolerance: float = 1.0e-12,
) -> RhoRedConstruction:
    w_values = _as_real_vector(w, 8, "w")
    zeta = zeta_from_w(w_values)
    radii = np.asarray(np.abs(zeta), dtype=np.float64)
    budget = float(np.sum(radii))
    gap = 4.0 - budget
    if gap < 0.0:
        qualifier = "within" if gap >= -budget_tolerance else "beyond"
        raise ValueError(
            f"R={budget:.17g} exceeds 4 ({qualifier} budget_tolerance); "
            "the exact constructive state is not defined for this floating "
            "target without changing the target data."
        )
    if delta is None:
        slack = np.full(4, gap / 4.0, dtype=np.float64)
    else:
        slack = _as_real_vector(delta, 4, "delta")
        if np.min(slack) < -budget_tolerance:
            raise ValueError("delta contains a materially negative component.")
        if abs(float(np.sum(slack)) - gap) > budget_tolerance:
            raise ValueError("delta does not sum to 4-R within tolerance.")
        slack = np.where(slack < 0.0, 0.0, slack)
    d = radii + slack
    hadamard_inverse = 0.25 * (H4 @ d)
    if abs(hadamard_inverse[0] - 1.0) > budget_tolerance:
        raise ArithmeticError("Constructed sector weights do not have total four.")
    q_ab, q_ac, q_bc = hadamard_inverse[1:]

    rho = np.zeros((8, 8), dtype=np.complex128)
    for sector_index, (epsilon, eta) in enumerate(SECTOR_SIGNS):
        e0, e1 = sector_basis_indices(epsilon, eta)
        rho[e0, e0] = d[sector_index] / 8.0
        rho[e1, e1] = d[sector_index] / 8.0
        rho[e0, e1] = np.conj(zeta[sector_index]) / 8.0
        rho[e1, e0] = zeta[sector_index] / 8.0
    return RhoRedConstruction(
        rho=rho,
        w=w_values.copy(),
        zeta=zeta,
        radii=radii,
        budget=budget,
        delta=slack,
        d=d,
        q_ab=float(q_ab),
        q_ac=float(q_ac),
        q_bc=float(q_bc),
    )


def construct_rho_red_from_gamma(
    gamma: ArrayLike,
    angles: Sequence[float],
    delta: ArrayLike | None = None,
    budget_tolerance: float = 1.0e-12,
) -> RhoRedConstruction:
    w = w_from_gamma(gamma, angles)
    return construct_rho_red_from_w(w, delta, budget_tolerance)


def rho_red_residuals(
    construction: RhoRedConstruction,
    gamma_target: ArrayLike | None = None,
    angles: Sequence[float] | None = None,
) -> dict[str, float]:
    result = density_residuals(construction.rho)
    direct_w = orthogonal_correlations_from_state(construction.rho)
    direct_zeta = zeta_from_density(construction.rho)
    result.update(
        {
            "w_max_abs": float(np.max(np.abs(direct_w - construction.w))),
            "zeta_max_abs": float(
                np.max(np.abs(direct_zeta - construction.zeta))
            ),
        }
    )
    if gamma_target is not None:
        if angles is None:
            raise ValueError("angles are required with gamma_target.")
        target = _as_real_vector(gamma_target, 8, "gamma_target")
        measurements = measurement_setting(angles)
        direct_gamma = correlations_from_state(construction.rho, measurements)
        result["gamma_max_abs"] = float(np.max(np.abs(direct_gamma - target)))
    return result


def equatorial_ket(phi: float) -> ComplexArray:
    return np.array([1.0, np.exp(1.0j * phi)], dtype=np.complex128) / np.sqrt(2.0)


def equatorial_product_ket(phases: Sequence[float]) -> ComplexArray:
    if len(phases) != 3:
        raise ValueError("phases must contain (phi_A,phi_B,phi_C).")
    a, b, c = (equatorial_ket(float(phi)) for phi in phases)
    return np.kron(a, np.kron(b, c))


def equatorial_product_zeta(phases: Sequence[float]) -> ComplexArray:
    if len(phases) != 3:
        raise ValueError("phases must contain (phi_A,phi_B,phi_C).")
    phi_a, phi_b, phi_c = (float(value) for value in phases)
    return np.asarray(
        [
            np.exp(1.0j * (phi_a + eps * phi_b + eta * phi_c))
            for eps, eta in SECTOR_SIGNS
        ],
        dtype=np.complex128,
    )


def random_qubit_ket(rng: np.random.Generator) -> ComplexArray:
    vector = rng.normal(size=2) + 1.0j * rng.normal(size=2)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RuntimeError("Random generator returned the zero qubit vector.")
    return np.asarray(vector / norm, dtype=np.complex128)


def random_product_density(rng: np.random.Generator) -> ComplexArray:
    ket = np.kron(
        random_qubit_ket(rng),
        np.kron(random_qubit_ket(rng), random_qubit_ket(rng)),
    )
    return np.outer(ket, ket.conj())


def haar_pure_density(
    rng: np.random.Generator, dimension: int = 8
) -> ComplexArray:
    if dimension < 1:
        raise ValueError("dimension must be positive.")
    ket = rng.normal(size=dimension) + 1.0j * rng.normal(size=dimension)
    norm = float(np.linalg.norm(ket))
    if norm == 0.0:
        raise RuntimeError("Random generator returned the zero state vector.")
    ket = np.asarray(ket / norm, dtype=np.complex128)
    return np.outer(ket, ket.conj())


def ginibre_hilbert_schmidt_density(
    rng: np.random.Generator, dimension: int = 8
) -> ComplexArray:
    if dimension < 1:
        raise ValueError("dimension must be positive.")
    ginibre = rng.normal(size=(dimension, dimension)) + 1.0j * rng.normal(
        size=(dimension, dimension)
    )
    rho = ginibre @ ginibre.conj().T
    return np.asarray(rho / np.trace(rho), dtype=np.complex128)


def random_fsp_density(
    rng: np.random.Generator, components: int = 4
) -> tuple[ComplexArray, RealArray]:
    if components < 1:
        raise ValueError("components must be positive.")
    weights = np.asarray(rng.dirichlet(np.ones(components)), dtype=np.float64)
    rho = np.zeros((8, 8), dtype=np.complex128)
    for weight in weights:
        rho += weight * random_product_density(rng)
    return rho, weights


def _bsp_vertex_array() -> RealArray:
    vertices: list[RealArray] = [np.zeros(4, dtype=np.float64)]
    vertices.extend(np.eye(4, dtype=np.float64))
    for i, j in combinations(range(4), 2):
        vertex = np.zeros(4, dtype=np.float64)
        vertex[i] = 1.0
        vertex[j] = 1.0
        vertices.append(vertex)
    return np.stack(vertices)


BSP_VERTICES: RealArray = _bsp_vertex_array()


def caratheodory_bsp_weights(
    x: ArrayLike,
    residual_tolerance: float = 1.0e-11,
    weight_tolerance: float = 1.0e-12,
) -> RealArray:
    values = _as_real_vector(x, 4, "x")
    if np.min(values) < -weight_tolerance:
        raise ValueError("x has a materially negative component.")
    if np.max(values) > 1.0 + weight_tolerance:
        raise ValueError("x exceeds the component cap one.")
    if float(np.sum(values)) > 2.0 + residual_tolerance:
        raise ValueError("x exceeds the total modulus budget two.")

    a_equal = np.vstack([np.ones(11), BSP_VERTICES.T])
    target = np.concatenate([[1.0], values])
    for subset_size in range(1, 6):
        for subset in combinations(range(11), subset_size):
            columns = a_equal[:, subset]
            if np.linalg.matrix_rank(columns) < subset_size:
                continue
            solution, *_ = np.linalg.lstsq(columns, target, rcond=None)
            residual = float(np.max(np.abs(columns @ solution - target)))
            if residual > residual_tolerance:
                continue
            if float(np.min(solution)) < -weight_tolerance:
                continue
            clipped = np.where(solution < 0.0, 0.0, solution)
            weights = np.zeros(11, dtype=np.float64)
            weights[list(subset)] = clipped
            total = float(np.sum(weights))
            if total <= 0.0:
                continue
            weights /= total
            reconstruction = weights @ BSP_VERTICES
            if max(
                abs(float(np.sum(weights)) - 1.0),
                float(np.max(np.abs(reconstruction - values))),
            ) <= residual_tolerance:
                return weights
    raise ArithmeticError(
        "No finite Caratheodory decomposition was found within the declared "
        "tolerances. Do not project or delete the target silently."
    )


@dataclass
class BSPPairKet:
    ket: ComplexArray
    partition: str
    sectors: tuple[int, int]
    requested_phases: tuple[float, float]
    entangled_phase: float
    separated_phase: float


def bsp_pair_ket(
    sector_i: int,
    sector_j: int,
    phase_i: float,
    phase_j: float,
) -> BSPPairKet:
    if sector_i == sector_j or sector_i not in range(4) or sector_j not in range(4):
        raise ValueError("sector_i and sector_j must be distinct indices 0,...,3.")
    phase_map = {int(sector_i): float(phase_i), int(sector_j): float(phase_j)}
    i, j = sorted((int(sector_i), int(sector_j)))
    eps_i, eta_i = SECTOR_SIGNS[i]
    eps_j, eta_j = SECTOR_SIGNS[j]

    if eps_i == eps_j:
        idx_plus = SECTOR_TO_INDEX[(eps_i, +1)]
        idx_minus = SECTOR_TO_INDEX[(eps_i, -1)]
        theta = 0.5 * (phase_map[idx_plus] + phase_map[idx_minus])
        phi = 0.5 * (phase_map[idx_plus] - phase_map[idx_minus])
        b = 0 if eps_i == +1 else 1
        phi_ab = np.zeros((2, 2), dtype=np.complex128)
        phi_ab[0, b] = 1.0 / np.sqrt(2.0)
        phi_ab[1, 1 - b] = np.exp(1.0j * theta) / np.sqrt(2.0)
        chi_c = equatorial_ket(phi)
        ket = np.einsum("ab,c->abc", phi_ab, chi_c).reshape(8)
        partition = "AB|C"
        entangled_phase, separated_phase = theta, phi
    elif eta_i == eta_j:
        idx_plus = SECTOR_TO_INDEX[(+1, eta_i)]
        idx_minus = SECTOR_TO_INDEX[(-1, eta_i)]
        theta = 0.5 * (phase_map[idx_plus] + phase_map[idx_minus])
        phi = 0.5 * (phase_map[idx_plus] - phase_map[idx_minus])
        c = 0 if eta_i == +1 else 1
        phi_ac = np.zeros((2, 2), dtype=np.complex128)
        phi_ac[0, c] = 1.0 / np.sqrt(2.0)
        phi_ac[1, 1 - c] = np.exp(1.0j * theta) / np.sqrt(2.0)
        chi_b = equatorial_ket(phi)
        ket = np.einsum("ac,b->abc", phi_ac, chi_b).reshape(8)
        partition = "AC|B"
        entangled_phase, separated_phase = theta, phi
    elif eps_i == -eps_j and eta_i == -eta_j:
        reference = i if eps_i == +1 else j
        complement = j if reference == i else i
        eps_ref, eta_ref = SECTOR_SIGNS[reference]
        phi = 0.5 * (phase_map[reference] + phase_map[complement])
        theta = 0.5 * (phase_map[reference] - phase_map[complement])
        b = 0 if eps_ref == +1 else 1
        c = 0 if eta_ref == +1 else 1
        phi_bc = np.zeros((2, 2), dtype=np.complex128)
        phi_bc[b, c] = 1.0 / np.sqrt(2.0)
        phi_bc[1 - b, 1 - c] = np.exp(1.0j * theta) / np.sqrt(2.0)
        chi_a = equatorial_ket(phi)
        ket = np.einsum("a,bc->abc", chi_a, phi_bc).reshape(8)
        partition = "A|BC"
        entangled_phase, separated_phase = theta, phi
    else:
        raise ValueError("The selected sectors do not form a manuscript pairing.")

    return BSPPairKet(
        ket=np.asarray(ket, dtype=np.complex128),
        partition=partition,
        sectors=(i, j),
        requested_phases=(phase_map[i], phase_map[j]),
        entangled_phase=float(entangled_phase),
        separated_phase=float(separated_phase),
    )


@dataclass
class BSPComponent:
    weight: float
    rho: ComplexArray
    partition: str
    parent_vertex_index: int
    parent_support: tuple[int, ...]
    sector_pair: tuple[int, int] | None
    sector_phases: tuple[float, float] | None


@dataclass
class BSPDecomposition:
    rho: ComplexArray
    target_zeta: ComplexArray
    x: RealArray
    vertex_weights: RealArray
    components: list[BSPComponent]
    residuals: dict[str, float]


def construct_bsp_decomposition(
    zeta: ArrayLike,
    residual_tolerance: float = 1.0e-11,
    weight_tolerance: float = 1.0e-12,
) -> BSPDecomposition:
    target = _as_complex_vector(zeta, 4, "zeta")
    x = np.asarray(np.abs(target) / 2.0, dtype=np.float64)
    vertex_weights = caratheodory_bsp_weights(
        x, residual_tolerance, weight_tolerance
    )
    unit_phases = np.ones(4, dtype=np.complex128)
    nonzero = np.abs(target) > 0.0
    unit_phases[nonzero] = target[nonzero] / np.abs(target[nonzero])
    arguments = np.angle(unit_phases)

    components: list[BSPComponent] = []
    mixed = np.zeros((8, 8), dtype=np.complex128)
    for vertex_index, outer_weight in enumerate(vertex_weights):
        if outer_weight <= weight_tolerance:
            continue
        support = tuple(np.flatnonzero(BSP_VERTICES[vertex_index] > 0.5).tolist())
        if len(support) == 0:
            rho_component = np.eye(8, dtype=np.complex128) / 8.0
            component = BSPComponent(
                weight=float(outer_weight),
                rho=rho_component,
                partition="FSP",
                parent_vertex_index=vertex_index,
                parent_support=support,
                sector_pair=None,
                sector_phases=None,
            )
            components.append(component)
            mixed += component.weight * component.rho
        elif len(support) == 2:
            i, j = support
            pair = bsp_pair_ket(i, j, arguments[i], arguments[j])
            rho_component = np.outer(pair.ket, pair.ket.conj())
            component = BSPComponent(
                weight=float(outer_weight),
                rho=rho_component,
                partition=pair.partition,
                parent_vertex_index=vertex_index,
                parent_support=support,
                sector_pair=pair.sectors,
                sector_phases=pair.requested_phases,
            )
            components.append(component)
            mixed += component.weight * component.rho
        elif len(support) == 1:
            i = support[0]
            partner = i ^ 1
            for partner_phase in (0.0, np.pi):
                pair = bsp_pair_ket(
                    i, partner, arguments[i], float(partner_phase)
                )
                rho_component = np.outer(pair.ket, pair.ket.conj())
                component = BSPComponent(
                    weight=float(outer_weight / 2.0),
                    rho=rho_component,
                    partition=pair.partition,
                    parent_vertex_index=vertex_index,
                    parent_support=support,
                    sector_pair=pair.sectors,
                    sector_phases=pair.requested_phases,
                )
                components.append(component)
                mixed += component.weight * component.rho
        else:
            raise ArithmeticError("A BSP modulus vertex has support larger than two.")

    weight_sum = float(sum(component.weight for component in components))
    direct_zeta = zeta_from_density(mixed)
    target_w = w_from_zeta(target)
    direct_w = orthogonal_correlations_from_state(mixed)
    residuals = density_residuals(mixed)
    residuals.update(
        {
            "weight_sum_abs": abs(weight_sum - 1.0),
            "min_component_weight": float(
                min(component.weight for component in components)
            ),
            "zeta_max_abs": float(np.max(np.abs(direct_zeta - target))),
            "w_max_abs": float(np.max(np.abs(direct_w - target_w))),
            "modulus_decomposition_max_abs": float(
                np.max(np.abs(vertex_weights @ BSP_VERTICES - x))
            ),
        }
    )
    return BSPDecomposition(
        rho=mixed,
        target_zeta=target,
        x=x,
        vertex_weights=vertex_weights,
        components=components,
        residuals=residuals,
    )


def two_qubit_correlations(sigma: ArrayLike) -> RealArray:
    state = _as_density(sigma, 4, "sigma")
    omega = np.empty((2, 2), dtype=np.float64)
    for a in range(2):
        for b in range(2):
            value = np.trace(
                state @ np.kron(TRANSVERSE_PAULIS[a], TRANSVERSE_PAULIS[b])
            )
            if abs(value.imag) > 1.0e-10:
                raise ValueError("A two-qubit correlation is not real.")
            omega[a, b] = float(value.real)
    return omega


def bipartite_Z(omega: ArrayLike) -> ComplexArray:
    matrix = np.asarray(omega, dtype=np.float64)
    if matrix.shape != (2, 2):
        raise ValueError(f"omega must have shape (2,2), got {matrix.shape}.")
    values = []
    for epsilon in (+1, -1):
        values.append(
            matrix[0, 0]
            - epsilon * matrix[1, 1]
            + 1.0j * (matrix[1, 0] + epsilon * matrix[0, 1])
        )
    return np.asarray(values, dtype=np.complex128)


@dataclass
class SigmaABConstruction:
    sigma: ComplexArray
    omega: RealArray
    z_values: ComplexArray
    budget: float
    delta: RealArray
    d: RealArray
    q: float
    residuals: dict[str, float]


def construct_sigma_ab(
    omega: ArrayLike,
    delta: ArrayLike | None = None,
    budget_tolerance: float = 1.0e-12,
) -> SigmaABConstruction:
    matrix = np.asarray(omega, dtype=np.float64)
    if matrix.shape != (2, 2):
        raise ValueError(f"omega must have shape (2,2), got {matrix.shape}.")
    z_values = bipartite_Z(matrix)
    radii = np.abs(z_values)
    budget = float(np.sum(radii))
    gap = 2.0 - budget
    if gap < 0.0:
        qualifier = "within" if gap >= -budget_tolerance else "beyond"
        raise ValueError(
            f"Two-qubit budget {budget:.17g} exceeds 2 ({qualifier} tolerance)."
        )
    if delta is None:
        slack = np.full(2, gap / 2.0, dtype=np.float64)
    else:
        slack = _as_real_vector(delta, 2, "delta")
        if np.min(slack) < -budget_tolerance:
            raise ValueError("delta contains a materially negative component.")
        if abs(float(np.sum(slack)) - gap) > budget_tolerance:
            raise ValueError("delta does not sum to 2-(|Z+|+|Z-|).")
        slack = np.where(slack < 0.0, 0.0, slack)
    d = radii + slack
    sigma = np.zeros((4, 4), dtype=np.complex128)
    sigma[0, 0] = sigma[3, 3] = d[0] / 4.0
    sigma[0, 3] = np.conj(z_values[0]) / 4.0
    sigma[3, 0] = z_values[0] / 4.0
    sigma[1, 1] = sigma[2, 2] = d[1] / 4.0
    sigma[1, 2] = np.conj(z_values[1]) / 4.0
    sigma[2, 1] = z_values[1] / 4.0
    q = 0.5 * (d[0] - d[1])
    direct = two_qubit_correlations(sigma)
    residuals = density_residuals(sigma)
    residuals["omega_max_abs"] = float(np.max(np.abs(direct - matrix)))
    return SigmaABConstruction(
        sigma=sigma,
        omega=matrix.copy(),
        z_values=z_values,
        budget=budget,
        delta=slack,
        d=d,
        q=float(q),
        residuals=residuals,
    )


def equatorial_ket_from_n(n: ArrayLike, norm_tolerance: float = 1.0e-12) -> ComplexArray:
    vector = _as_real_vector(n, 2, "n")
    norm = float(np.linalg.norm(vector))
    if abs(norm - 1.0) > norm_tolerance:
        raise ValueError(f"n must be a unit vector; norm is {norm:.17g}.")
    phi = float(np.arctan2(vector[1], vector[0]))
    return equatorial_ket(phi)


def rank_one_w(n: ArrayLike, omega: ArrayLike) -> RealArray:
    vector = _as_real_vector(n, 2, "n")
    matrix = np.asarray(omega, dtype=np.float64)
    if matrix.shape != (2, 2):
        raise ValueError("omega must have shape (2,2).")
    tensor = np.einsum("ab,c->abc", matrix, vector)
    return vectorize_afast(tensor)


@dataclass
class RankOneConstruction:
    rho: ComplexArray
    n: RealArray
    omega: RealArray
    w: RealArray
    sigma_construction: SigmaABConstruction
    residuals: dict[str, float]


def construct_rank_one_product_state(
    n: ArrayLike,
    omega: ArrayLike,
    budget_tolerance: float = 1.0e-12,
) -> RankOneConstruction:
    vector = _as_real_vector(n, 2, "n")
    ket_n = equatorial_ket_from_n(vector)
    sigma = construct_sigma_ab(omega, budget_tolerance=budget_tolerance)
    rho_c = np.outer(ket_n, ket_n.conj())
    rho = np.kron(sigma.sigma, rho_c)
    w_target = rank_one_w(vector, sigma.omega)
    direct_w = orthogonal_correlations_from_state(rho)
    zeta = zeta_from_w(w_target)
    expected_zeta = np.empty(4, dtype=np.complex128)
    z_plus, z_minus = sigma.z_values
    for index, (epsilon, eta) in enumerate(SECTOR_SIGNS):
        z_epsilon = z_plus if epsilon == +1 else z_minus
        expected_zeta[index] = (vector[0] + 1.0j * eta * vector[1]) * z_epsilon
    unfolding = np.column_stack(
        [
            vectorize_slice_afast(unvectorize_afast(w_target)[:, :, c])
            for c in range(2)
        ]
    )
    singular_values = np.linalg.svd(unfolding, compute_uv=False)
    residuals = density_residuals(rho)
    residuals.update(
        {
            "w_max_abs": float(np.max(np.abs(direct_w - w_target))),
            "zeta_factorization_max_abs": float(
                np.max(np.abs(zeta - expected_zeta))
            ),
            "budget_identity_abs": abs(
                float(np.sum(np.abs(zeta))) - 2.0 * sigma.budget
            ),
            "unfolding_second_singular_value": float(singular_values[-1]),
        }
    )
    return RankOneConstruction(
        rho=rho,
        n=vector.copy(),
        omega=sigma.omega.copy(),
        w=w_target,
        sigma_construction=sigma,
        residuals=residuals,
    )


def rank_one_radial_bound(omega_direction: ArrayLike) -> float:
    budget = float(np.sum(np.abs(bipartite_Z(omega_direction))))
    if budget == 0.0:
        raise ValueError("omega_direction must be nonzero.")
    return 2.0 / budget


def random_rank_one_construction(
    rng: np.random.Generator,
    target_bipartite_budget: float = 1.5,
) -> RankOneConstruction:
    target = float(target_bipartite_budget)
    if target < 0.0 or target > 2.0:
        raise ValueError("target_bipartite_budget must lie in [0,2].")
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    n = np.array([np.cos(phi), np.sin(phi)], dtype=np.float64)
    if target == 0.0:
        omega = np.zeros((2, 2), dtype=np.float64)
    else:
        omega = rng.normal(size=(2, 2))
        raw_budget = float(np.sum(np.abs(bipartite_Z(omega))))
        while raw_budget == 0.0:
            omega = rng.normal(size=(2, 2))
            raw_budget = float(np.sum(np.abs(bipartite_Z(omega))))
        omega *= target / raw_budget
        achieved = float(np.sum(np.abs(bipartite_Z(omega))))
        if achieved > target:
    # Move a boundary point inward when floating-point rounding makes it infeasible.
            inward_target = float(np.nextafter(target, 0.0))
            omega *= inward_target / achieved
    return construct_rank_one_product_state(n, omega)


def _validate_permutation(order: Sequence[int]) -> tuple[int, int, int]:
    permutation = tuple(int(value) for value in order)
    if sorted(permutation) != [0, 1, 2]:
        raise ValueError(f"order must be a permutation of (0,1,2), got {order}.")
    return permutation


def permute_correlation_tensor(tensor: ArrayLike, order: Sequence[int]) -> RealArray:
    array = np.asarray(tensor, dtype=np.float64)
    if array.shape != (2, 2, 2):
        raise ValueError("tensor must have shape (2,2,2).")
    return np.transpose(array, _validate_permutation(order))


def unpermute_correlation_tensor(tensor: ArrayLike, order: Sequence[int]) -> RealArray:
    permutation = _validate_permutation(order)
    return permute_correlation_tensor(tensor, np.argsort(permutation))


def permute_density_to_order(rho: ArrayLike, order: Sequence[int]) -> ComplexArray:
    state = _as_density(rho, 8)
    permutation = _validate_permutation(order)
    tensor = state.reshape((2, 2, 2, 2, 2, 2))
    axes = permutation + tuple(3 + np.asarray(permutation))
    return np.asarray(tensor.transpose(axes).reshape((8, 8)), dtype=np.complex128)


def unpermute_density_from_order(rho: ArrayLike, order: Sequence[int]) -> ComplexArray:
    permutation = _validate_permutation(order)
    inverse = tuple(int(value) for value in np.argsort(permutation))
    return permute_density_to_order(rho, inverse)


def one_degenerate_order(party: int) -> tuple[int, int, int]:
    p = int(party)
    if p not in range(3):
        raise ValueError("party must be 0 (A), 1 (B), or 2 (C).")
    return tuple(index for index in range(3) if index != p) + (p,)


def embed_one_degenerate(
    surviving_slice: ArrayLike, party: int, sign: int
) -> RealArray:
    surviving = np.asarray(surviving_slice, dtype=np.float64)
    if surviving.shape != (2, 2):
        raise ValueError("surviving_slice must have shape (2,2).")
    s = _validate_sign(sign)
    canonical = np.empty((2, 2, 2), dtype=np.float64)
    canonical[:, :, 0] = surviving
    canonical[:, :, 1] = s * surviving
    return unpermute_correlation_tensor(canonical, one_degenerate_order(party))


def extract_one_degenerate(
    tensor: ArrayLike, party: int, sign: int
) -> tuple[RealArray, float]:
    canonical = permute_correlation_tensor(tensor, one_degenerate_order(party))
    s = _validate_sign(sign)
    residual = float(np.max(np.abs(canonical[:, :, 1] - s * canonical[:, :, 0])))
    return np.asarray(canonical[:, :, 0], dtype=np.float64), residual


def two_degenerate_order(remaining_party: int) -> tuple[int, int, int]:
    remaining = int(remaining_party)
    if remaining not in range(3):
        raise ValueError("remaining_party must be 0, 1, or 2.")
    return (remaining,) + tuple(index for index in range(3) if index != remaining)


def embed_two_degenerate(
    g: ArrayLike,
    remaining_party: int,
    degenerate_signs: Sequence[int],
) -> RealArray:
    values = _as_real_vector(g, 2, "g")
    if len(degenerate_signs) != 2:
        raise ValueError("degenerate_signs must contain two signs.")
    s1, s2 = (_validate_sign(sign) for sign in degenerate_signs)
    canonical = np.empty((2, 2, 2), dtype=np.float64)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                canonical[x, y, z] = (s1**y) * (s2**z) * values[x]
    return unpermute_correlation_tensor(
        canonical, two_degenerate_order(remaining_party)
    )


def extract_two_degenerate(
    tensor: ArrayLike,
    remaining_party: int,
    degenerate_signs: Sequence[int],
) -> tuple[RealArray, float]:
    if len(degenerate_signs) != 2:
        raise ValueError("degenerate_signs must contain two signs.")
    s1, s2 = (_validate_sign(sign) for sign in degenerate_signs)
    canonical = permute_correlation_tensor(
        tensor, two_degenerate_order(remaining_party)
    )
    g = np.asarray(canonical[:, 0, 0], dtype=np.float64)
    expected = np.empty_like(canonical)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                expected[x, y, z] = (s1**y) * (s2**z) * g[x]
    return g, float(np.max(np.abs(canonical - expected)))


def embed_three_degenerate(g: float, signs: Sequence[int]) -> RealArray:
    if len(signs) != 3:
        raise ValueError("signs must contain (s_A,s_B,s_C).")
    s_a, s_b, s_c = (_validate_sign(sign) for sign in signs)
    tensor = np.empty((2, 2, 2), dtype=np.float64)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                tensor[x, y, z] = (
                    (s_a**x) * (s_b**y) * (s_c**z) * float(g)
                )
    return tensor


def extract_three_degenerate(
    tensor: ArrayLike, signs: Sequence[int]
) -> tuple[float, float]:
    array = np.asarray(tensor, dtype=np.float64)
    if array.shape != (2, 2, 2):
        raise ValueError("tensor must have shape (2,2,2).")
    value = float(array[0, 0, 0])
    expected = embed_three_degenerate(value, signs)
    return value, float(np.max(np.abs(array - expected)))


def bloch_ellipse_value(g: ArrayLike, alpha: float) -> float:
    values = _as_real_vector(g, 2, "g")
    return float(
        values[0] ** 2
        + values[1] ** 2
        - 2.0 * np.cos(alpha) * values[0] * values[1]
    )


def one_degenerate_radial_bound(
    surviving_direction: ArrayLike,
    first_angle: float,
    second_angle: float,
) -> float:
    surviving = np.asarray(surviving_direction, dtype=np.float64)
    if surviving.shape != (2, 2):
        raise ValueError("surviving_direction must have shape (2,2).")
    k_remaining = np.kron(local_K(second_angle), local_K(first_angle))
    omega = unvectorize_slice_afast(
        k_remaining @ vectorize_slice_afast(surviving)
    )
    return rank_one_radial_bound(omega)


def two_degenerate_radial_bound(g_direction: ArrayLike, alpha: float) -> float:
    quadratic = bloch_ellipse_value(g_direction, alpha)
    if quadratic <= 0.0:
        raise ValueError("g_direction must be nonzero in the ellipse metric.")
    sine = float(np.sin(alpha))
    if abs(sine) <= 1.0e-14:
        raise ValueError("The remaining party must be nondegenerate.")
    return abs(sine) / np.sqrt(quadratic)


def three_degenerate_radial_bound(g_direction: float) -> float:
    magnitude = abs(float(g_direction))
    if magnitude == 0.0:
        raise ValueError("g_direction must be nonzero.")
    return 1.0 / magnitude


@dataclass
class DegenerateConstruction:
    rho: ComplexArray
    gamma: RealArray
    measurements: tuple[tuple[ComplexArray, ComplexArray], ...]
    residuals: dict[str, float]
    metadata: dict[str, object]


def construct_one_degenerate_state(
    surviving_slice: ArrayLike,
    party: int,
    sign: int,
    nondegenerate_angles: Mapping[int, float],
    budget_tolerance: float = 1.0e-12,
) -> DegenerateConstruction:
    order = one_degenerate_order(party)
    first, second, degenerate = order
    try:
        alpha_first = float(nondegenerate_angles[first])
        alpha_second = float(nondegenerate_angles[second])
    except KeyError as error:
        raise ValueError("Angles for both nondegenerate parties are required.") from error
    surviving = np.asarray(surviving_slice, dtype=np.float64)
    if surviving.shape != (2, 2):
        raise ValueError("surviving_slice must have shape (2,2).")
    k_remaining = np.kron(local_K(alpha_second), local_K(alpha_first))
    omega = unvectorize_slice_afast(
        k_remaining @ vectorize_slice_afast(surviving)
    )
    sigma = construct_sigma_ab(omega, budget_tolerance=budget_tolerance)
    plus_x = equatorial_ket(0.0)
    rho_can = np.kron(sigma.sigma, np.outer(plus_x, plus_x.conj()))
    rho = unpermute_density_from_order(rho_can, order)
    gamma_tensor = embed_one_degenerate(surviving, party, sign)
    gamma = vectorize_afast(gamma_tensor)
    angles: list[float | None] = [None, None, None]
    angles[first] = alpha_first
    angles[second] = alpha_second
    degenerate_flags: list[int | None] = [None, None, None]
    degenerate_flags[degenerate] = _validate_sign(sign)
    measurements = measurement_setting(angles, degenerate_flags)
    direct = correlations_from_state(rho, measurements)
    residuals = density_residuals(rho)
    residuals["gamma_max_abs"] = float(np.max(np.abs(direct - gamma)))
    residuals["consistency_max_abs"] = extract_one_degenerate(
        gamma_tensor, party, sign
    )[1]
    return DegenerateConstruction(
        rho=rho,
        gamma=gamma,
        measurements=measurements,
        residuals=residuals,
        metadata={
            "case": "one",
            "degenerate_party": int(party),
            "sign": int(sign),
            "canonical_order": order,
            "omega": omega,
        },
    )


def construct_two_degenerate_state(
    g: ArrayLike,
    remaining_party: int,
    alpha: float,
    degenerate_signs: Sequence[int],
    ellipse_tolerance: float = 1.0e-12,
) -> DegenerateConstruction:
    values = _as_real_vector(g, 2, "g")
    sine = float(np.sin(alpha))
    if abs(sine) <= 1.0e-14:
        raise ValueError("The remaining party must be nondegenerate.")
    left = bloch_ellipse_value(values, alpha)
    right = sine * sine
    if left > right + ellipse_tolerance:
        raise ValueError("g lies outside the Bloch ellipse.")
    r1 = float(values[0])
    r2 = float((values[1] - np.cos(alpha) * values[0]) / sine)
    rho_remaining = 0.5 * (I2 + r1 * X + r2 * Y)
    plus_x = np.outer(equatorial_ket(0.0), equatorial_ket(0.0).conj())
    order = two_degenerate_order(remaining_party)
    degenerate_parties = order[1:]
    if len(degenerate_signs) != 2:
        raise ValueError("degenerate_signs must contain two signs.")
    signs = tuple(_validate_sign(sign) for sign in degenerate_signs)
    local_states: list[ComplexArray] = [plus_x.copy() for _ in range(3)]
    local_states[int(remaining_party)] = rho_remaining
    rho = np.kron(local_states[0], np.kron(local_states[1], local_states[2]))
    gamma_tensor = embed_two_degenerate(values, remaining_party, signs)
    gamma = vectorize_afast(gamma_tensor)
    angles: list[float | None] = [None, None, None]
    angles[int(remaining_party)] = float(alpha)
    flags: list[int | None] = [None, None, None]
    for p, sign in zip(degenerate_parties, signs):
        flags[p] = sign
    measurements = measurement_setting(angles, flags)
    direct = correlations_from_state(rho, measurements)
    residuals = density_residuals(rho)
    residuals.update(
        {
            "gamma_max_abs": float(np.max(np.abs(direct - gamma))),
            "consistency_max_abs": extract_two_degenerate(
                gamma_tensor, remaining_party, signs
            )[1],
            "ellipse_slack": float(right - left),
        }
    )
    return DegenerateConstruction(
        rho=rho,
        gamma=gamma,
        measurements=measurements,
        residuals=residuals,
        metadata={
            "case": "two",
            "remaining_party": int(remaining_party),
            "degenerate_parties": degenerate_parties,
            "signs": signs,
            "canonical_order": order,
            "bloch_vector": (r1, r2, 0.0),
        },
    )


def construct_three_degenerate_state(
    g: float,
    signs: Sequence[int],
    scalar_tolerance: float = 1.0e-12,
) -> DegenerateConstruction:
    value = float(g)
    if abs(value) > 1.0 + scalar_tolerance:
        raise ValueError("g lies outside the interval [-1,1].")
    validated_signs = tuple(_validate_sign(sign) for sign in signs)
    if len(validated_signs) != 3:
        raise ValueError("signs must contain three entries.")
    rho_a = 0.5 * (I2 + value * X)
    plus_x = np.outer(equatorial_ket(0.0), equatorial_ket(0.0).conj())
    rho = np.kron(rho_a, np.kron(plus_x, plus_x))
    gamma_tensor = embed_three_degenerate(value, validated_signs)
    gamma = vectorize_afast(gamma_tensor)
    measurements = measurement_setting(
        (None, None, None), validated_signs
    )
    direct = correlations_from_state(rho, measurements)
    residuals = density_residuals(rho)
    residuals.update(
        {
            "gamma_max_abs": float(np.max(np.abs(direct - gamma))),
            "consistency_max_abs": extract_three_degenerate(
                gamma_tensor, validated_signs
            )[1],
            "interval_slack": float(1.0 - abs(value)),
        }
    )
    return DegenerateConstruction(
        rho=rho,
        gamma=gamma,
        measurements=measurements,
        residuals=residuals,
        metadata={"case": "three", "signs": validated_signs},
    )


def permutation_roundtrip_residuals(
    tensor: ArrayLike, rho: ArrayLike, order: Sequence[int]
) -> dict[str, float]:
    original_tensor = np.asarray(tensor, dtype=np.float64)
    original_rho = _as_density(rho, 8)
    tensor_roundtrip = unpermute_correlation_tensor(
        permute_correlation_tensor(original_tensor, order), order
    )
    rho_roundtrip = unpermute_density_from_order(
        permute_density_to_order(original_rho, order), order
    )
    return {
        "tensor_roundtrip_max_abs": float(
            np.max(np.abs(tensor_roundtrip - original_tensor))
        ),
        "density_roundtrip_max_abs": float(
            np.max(np.abs(rho_roundtrip - original_rho))
        ),
    }


def _require_small(name: str, value: float, tolerance: float) -> None:
    if not np.isfinite(value) or abs(value) > tolerance:
        raise AssertionError(f"{name}={value:.6e} exceeds {tolerance:.6e}.")


def run_internal_tests(
    seed: int = 20260713, tolerance: float = 2.0e-11
) -> dict[str, float | int]:
    if isinstance(tolerance, (bool, np.bool_)):
        raise ValueError("tolerance must be positive and finite.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite.")
    rng = np.random.Generator(np.random.PCG64(seed))
    maxima: dict[str, float | int] = {
        "seed": int(seed),
        "tolerance": tolerance,
    }

    tensor = np.arange(8, dtype=np.float64).reshape((2, 2, 2))
    vec = vectorize_afast(tensor)
    expected_vec = np.array([0.0, 4.0, 2.0, 6.0, 1.0, 5.0, 3.0, 7.0])
    vectorization_error = float(np.max(np.abs(vec - expected_vec)))
    vectorization_error = max(
        vectorization_error,
        float(np.max(np.abs(unvectorize_afast(vec) - tensor))),
    )
    _require_small("vectorization", vectorization_error, tolerance)
    maxima["vectorization_max_abs"] = vectorization_error

    angles = (np.pi / 2.0, np.pi / 3.0, 2.0 * np.pi / 3.0)
    identity_error = float(
        np.max(np.abs(k_matrix(angles) @ lambda_matrix(angles) - np.eye(8)))
    )
    _require_small("KLambda", identity_error, tolerance)
    maxima["coordinate_inverse_max_abs"] = identity_error

    w = rng.normal(size=8)
    gamma = gamma_from_w(w, angles)
    transform_error = float(np.max(np.abs(w_from_gamma(gamma, angles) - w)))
    _require_small("gamma-w", transform_error, tolerance)
    maxima["gamma_w_roundtrip_max_abs"] = transform_error

    zeta = zeta_from_w(w)
    zeta_inverse_error = float(np.max(np.abs(w_from_zeta(zeta) - w)))
    _require_small("zeta inverse", zeta_inverse_error, tolerance)
    maxima["zeta_roundtrip_max_abs"] = zeta_inverse_error

    quadratic = quadratic_sector_values_from_gamma(gamma, angles)
    quadratic_error = float(np.max(np.abs(quadratic - np.abs(zeta) ** 2)))
    _require_small("F quadratic", quadratic_error, tolerance)
    maxima["quadratic_form_max_abs"] = quadratic_error

    coefficients = rng.normal(size=8)
    measurements = measurement_setting(angles)
    beta = bell_sector_responses(coefficients, angles)
    direct_bell = bell_operator(coefficients, measurements)
    bell_support_error = abs(
        float(np.max(np.linalg.eigvalsh(direct_bell)))
        - quantum_support_from_beta(beta)
    )
    partition_supports = fixed_partition_supports_from_beta(beta)
    bell_support_error = max(
        bell_support_error,
        abs(max(partition_supports.values()) - bsp_support_from_beta(beta)),
    )
    phi_b, phi_c = 0.29, -0.84
    fsp_objective = float(fsp_support_two_phase_objective(beta, phi_b, phi_c))
    phase_sum = sum(
        np.conj(value) * np.exp(1.0j * (eps * phi_b + eta * phi_c))
        for value, (eps, eta) in zip(beta, SECTOR_SIGNS)
    )
    phi_a = -float(np.angle(phase_sum))
    fsp_ket = equatorial_product_ket((phi_a, phi_b, phi_c))
    fsp_direct = float(
        np.real(np.vdot(fsp_ket, direct_bell @ fsp_ket))
    )
    bell_support_error = max(bell_support_error, abs(fsp_direct - fsp_objective))
    _require_small("Bell support helpers", bell_support_error, tolerance)
    maxima["bell_support_helper_max_abs"] = bell_support_error

    w_inside = w * (2.5 / coherence_budget_from_w(w))
    gamma_inside = gamma_from_w(w_inside, angles)
    rho_red = construct_rho_red_from_w(w_inside)
    rho_errors = rho_red_residuals(rho_red, gamma_inside, angles)
    for key in ("hermiticity_fro", "trace_abs", "psd_violation", "w_max_abs", "zeta_max_abs", "gamma_max_abs"):
        _require_small(f"rho_red {key}", rho_errors[key], tolerance)
    maxima["rho_red_max_abs"] = max(
        rho_errors[key]
        for key in ("hermiticity_fro", "trace_abs", "psd_violation", "w_max_abs", "zeta_max_abs", "gamma_max_abs")
    )

    phases = (0.37, -1.2, 2.1)
    product_ket = equatorial_product_ket(phases)
    product_rho = np.outer(product_ket, product_ket.conj())
    fsp_error = float(
        np.max(np.abs(zeta_from_density(product_rho) - equatorial_product_zeta(phases)))
    )
    _require_small("FSP phase", fsp_error, tolerance)
    maxima["fsp_phase_max_abs"] = fsp_error

    haar_errors = density_residuals(haar_pure_density(rng))
    ginibre_errors = density_residuals(ginibre_hilbert_schmidt_density(rng))
    random_density_error = max(
        haar_errors["hermiticity_fro"],
        haar_errors["trace_abs"],
        haar_errors["psd_violation"],
        ginibre_errors["hermiticity_fro"],
        ginibre_errors["trace_abs"],
        ginibre_errors["psd_violation"],
    )
    _require_small("random density helpers", random_density_error, tolerance)
    maxima["random_density_helper_max_abs"] = random_density_error

    pair_error = 0.0
    for i, j in combinations(range(4), 2):
        phase_i = 0.23 + 0.11 * i
        phase_j = -0.41 + 0.07 * j
        pair = bsp_pair_ket(i, j, phase_i, phase_j)
        rho_pair = np.outer(pair.ket, pair.ket.conj())
        actual = zeta_from_density(rho_pair)
        expected = np.zeros(4, dtype=np.complex128)
        expected[i] = 2.0 * np.exp(1.0j * phase_i)
        expected[j] = 2.0 * np.exp(1.0j * phase_j)
        pair_error = max(pair_error, float(np.max(np.abs(actual - expected))))
    _require_small("six BSP pairs", pair_error, tolerance)
    maxima["bsp_pair_max_abs"] = pair_error

    x_target = np.array([0.81, 0.37, 0.42, 0.19], dtype=np.float64)
    zeta_target = 2.0 * x_target * np.exp(
        1.0j * np.array([0.2, -0.7, 1.3, -2.0])
    )
    bsp = construct_bsp_decomposition(zeta_target)
    for key in (
        "hermiticity_fro",
        "trace_abs",
        "psd_violation",
        "weight_sum_abs",
        "zeta_max_abs",
        "w_max_abs",
        "modulus_decomposition_max_abs",
    ):
        _require_small(f"BSP decomposition {key}", bsp.residuals[key], tolerance)
    maxima["bsp_decomposition_max_abs"] = max(
        bsp.residuals[key]
        for key in (
            "hermiticity_fro",
            "trace_abs",
            "psd_violation",
            "weight_sum_abs",
            "zeta_max_abs",
            "w_max_abs",
            "modulus_decomposition_max_abs",
        )
    )
    maxima["bsp_component_count"] = len(bsp.components)

    omega = rng.normal(size=(2, 2))
    omega *= 1.4 / float(np.sum(np.abs(bipartite_Z(omega))))
    sigma = construct_sigma_ab(omega)
    for key in ("hermiticity_fro", "trace_abs", "psd_violation", "omega_max_abs"):
        _require_small(f"sigma_AB {key}", sigma.residuals[key], tolerance)
    maxima["sigma_ab_max_abs"] = max(
        sigma.residuals[key]
        for key in ("hermiticity_fro", "trace_abs", "psd_violation", "omega_max_abs")
    )

    phi_n = 0.73
    n = np.array([np.cos(phi_n), np.sin(phi_n)], dtype=np.float64)
    rank_one = construct_rank_one_product_state(n, omega)
    for key in ("hermiticity_fro", "trace_abs", "psd_violation", "w_max_abs", "zeta_factorization_max_abs", "budget_identity_abs", "unfolding_second_singular_value"):
        _require_small(f"rank one {key}", rank_one.residuals[key], tolerance)
    maxima["rank_one_max_abs"] = max(
        rank_one.residuals[key]
        for key in ("hermiticity_fro", "trace_abs", "psd_violation", "w_max_abs", "zeta_factorization_max_abs", "budget_identity_abs", "unfolding_second_singular_value")
    )

    random_rho = random_product_density(rng)
    random_tensor = rng.normal(size=(2, 2, 2))
    permutation_error = 0.0
    for order in ((0, 1, 2), (0, 2, 1), (1, 2, 0), (2, 0, 1)):
        roundtrip = permutation_roundtrip_residuals(random_tensor, random_rho, order)
        permutation_error = max(permutation_error, *roundtrip.values())
    _require_small("party permutation", permutation_error, tolerance)
    maxima["permutation_roundtrip_max_abs"] = permutation_error

    surviving = np.array([[0.1, -0.2], [0.05, 0.17]], dtype=np.float64)
    degenerate_pattern_error = 0.0
    for party in range(3):
        for sign in (-1, +1):
            one = embed_one_degenerate(surviving, party, sign)
            degenerate_pattern_error = max(
                degenerate_pattern_error,
                extract_one_degenerate(one, party, sign)[1],
            )
    for remaining in range(3):
        for signs in ((-1, -1), (-1, +1), (+1, -1), (+1, +1)):
            two = embed_two_degenerate((0.2, -0.1), remaining, signs)
            degenerate_pattern_error = max(
                degenerate_pattern_error,
                extract_two_degenerate(two, remaining, signs)[1],
            )
    for signs in (
        (-1, -1, -1),
        (-1, -1, +1),
        (-1, +1, -1),
        (-1, +1, +1),
        (+1, -1, -1),
        (+1, -1, +1),
        (+1, +1, -1),
        (+1, +1, +1),
    ):
        three = embed_three_degenerate(0.31, signs)
        degenerate_pattern_error = max(
            degenerate_pattern_error, extract_three_degenerate(three, signs)[1]
        )
    _require_small("degenerate patterns", degenerate_pattern_error, tolerance)
    maxima["degenerate_pattern_max_abs"] = degenerate_pattern_error

    constructive_degenerate_error = 0.0
    degenerate_constructions: list[DegenerateConstruction] = []
    for party in range(3):
        nondegenerate = {
            index: np.pi / 2.0 for index in range(3) if index != party
        }
        for sign in (-1, +1):
            degenerate_constructions.append(
                construct_one_degenerate_state(
                    surviving,
                    party=party,
                    sign=sign,
                    nondegenerate_angles=nondegenerate,
                )
            )
    for remaining in range(3):
        for signs in ((-1, -1), (-1, +1), (+1, -1), (+1, +1)):
            degenerate_constructions.append(
                construct_two_degenerate_state(
                    (0.22, -0.08),
                    remaining_party=remaining,
                    alpha=np.pi / 2.0,
                    degenerate_signs=signs,
                )
            )
    for signs in (
        (-1, -1, -1),
        (-1, -1, +1),
        (-1, +1, -1),
        (-1, +1, +1),
        (+1, -1, -1),
        (+1, -1, +1),
        (+1, +1, -1),
        (+1, +1, +1),
    ):
        degenerate_constructions.append(
            construct_three_degenerate_state(0.43, signs)
        )
    for construction in degenerate_constructions:
        for key in (
            "hermiticity_fro",
            "trace_abs",
            "psd_violation",
            "gamma_max_abs",
            "consistency_max_abs",
        ):
            constructive_degenerate_error = max(
                constructive_degenerate_error, construction.residuals[key]
            )
    _require_small(
        "degenerate constructive states", constructive_degenerate_error, tolerance
    )
    maxima["degenerate_construction_max_abs"] = constructive_degenerate_error
    maxima["degenerate_construction_count"] = len(degenerate_constructions)
    maxima["overall_max_abs"] = max(
        float(value)
        for key, value in maxima.items()
        if key.endswith("max_abs")
    )
    return maxima


__all__ = [
    "A_FASTEST_TRIPLES",
    "A_SECTORS",
    "BSPComponent",
    "BSPDecomposition",
    "BSPPairKet",
    "BSP_VERTICES",
    "DegenerateConstruction",
    "H4",
    "I2",
    "Q_SECTORS",
    "RankOneConstruction",
    "RhoRedConstruction",
    "SECTOR_SIGNS",
    "SigmaABConstruction",
    "TRANSVERSE_PAULIS",
    "U_SECTORS",
    "V_SECTORS",
    "X",
    "Y",
    "Z",
    "bell_operator",
    "bell_sector_responses",
    "bipartite_Z",
    "bloch_ellipse_value",
    "bsp_support_from_beta",
    "bsp_pair_ket",
    "caratheodory_bsp_weights",
    "coherence_budget_from_gamma",
    "coherence_budget_from_w",
    "construct_bsp_decomposition",
    "construct_one_degenerate_state",
    "construct_rank_one_product_state",
    "construct_rho_red_from_gamma",
    "construct_rho_red_from_w",
    "construct_sigma_ab",
    "construct_three_degenerate_state",
    "construct_two_degenerate_state",
    "coordinate_condition_numbers",
    "correlations_from_state",
    "density_residuals",
    "embed_one_degenerate",
    "embed_three_degenerate",
    "embed_two_degenerate",
    "equatorial_ket",
    "equatorial_ket_from_n",
    "equatorial_product_ket",
    "equatorial_product_zeta",
    "extract_one_degenerate",
    "extract_three_degenerate",
    "extract_two_degenerate",
    "full_correlation_operators",
    "fixed_partition_supports_from_beta",
    "gamma_from_w",
    "gamma_sector_coefficients",
    "k_matrix",
    "ginibre_hilbert_schmidt_density",
    "haar_pure_density",
    "lambda_matrix",
    "local_K",
    "local_L",
    "local_measurement_pair",
    "measurement_setting",
    "one_degenerate_order",
    "orthogonal_correlation_operators",
    "orthogonal_correlations_from_state",
    "permutation_roundtrip_residuals",
    "permute_correlation_tensor",
    "permute_density_to_order",
    "pulled_back_forms",
    "quadratic_sector_values_from_gamma",
    "quantum_support_from_beta",
    "random_fsp_density",
    "random_product_density",
    "random_qubit_ket",
    "random_rank_one_construction",
    "rank_one_w",
    "rank_one_radial_bound",
    "rho_red_residuals",
    "run_internal_tests",
    "sector_basis_indices",
    "sector_radii_from_gamma",
    "sector_radii_from_w",
    "sector_uv",
    "fsp_support_single_phase_objective",
    "fsp_support_two_phase_objective",
    "one_degenerate_radial_bound",
    "three_degenerate_radial_bound",
    "two_degenerate_radial_bound",
    "two_degenerate_order",
    "two_qubit_correlations",
    "unpermute_correlation_tensor",
    "unpermute_density_from_order",
    "unvectorize_afast",
    "unvectorize_slice_afast",
    "vectorize_afast",
    "vectorize_slice_afast",
    "w_from_gamma",
    "w_from_zeta",
    "zeta_from_density",
    "zeta_from_gamma",
    "zeta_from_w",
]
