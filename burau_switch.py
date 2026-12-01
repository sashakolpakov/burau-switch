"""Constructive unitary Burau representation and its braid order witness.

The Squier form supplies a common similarity into U(2) on Omega_+.
Each resulting generator is reconstructed from ordinary Euler rotations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.linalg as la


TWO_PI = 2.0 * np.pi
INNER_LEFT = 2.0 * np.pi / 3.0
INNER_RIGHT = 4.0 * np.pi / 3.0


def squier_form(omega: float) -> np.ndarray:
    """Return the specialized 2-by-2 Squier form J(omega)."""
    diagonal = 2.0 * np.cos(omega / 2.0)
    return np.array([[diagonal, -1.0], [-1.0, diagonal]], dtype=complex)


def beta_generator(index: int, s: complex) -> np.ndarray:
    """Return Squier's modified reduced Burau generator beta_i."""
    if index == 1:
        return np.array([[-s**2, s], [0.0, 1.0]], dtype=complex)
    if index == 2:
        return np.array([[1.0, 0.0], [s, -s**2]], dtype=complex)
    raise ValueError("index must be 1 or 2")


def beta_word(word: list[tuple[int, int]], s: complex) -> np.ndarray:
    """Evaluate a braid word [(generator, integer power), ...]."""
    result = np.eye(2, dtype=complex)
    for index, power in word:
        generator = beta_generator(index, s)
        if power < 0:
            generator = la.inv(generator)
        for _ in range(abs(power)):
            result = result @ generator
    return result


def definiteness_sign(omega: float) -> int | None:
    """Return epsilon for which H=epsilon*J is positive definite."""
    if 0.0 < omega < INNER_LEFT:
        return 1
    if INNER_RIGHT < omega < TWO_PI:
        return -1
    return None


def positive_form(omega: float) -> np.ndarray:
    """Return the sign-normalized positive form H on Omega_+."""
    sign = definiteness_sign(omega)
    if sign is None:
        raise ValueError("omega is outside the Squier definiteness region")
    return sign * squier_form(omega)


def positive_square_root(matrix: np.ndarray, tolerance: float = 1e-13) -> np.ndarray:
    """Return the positive Hermitian square root of a positive matrix."""
    eigenvalues, eigenvectors = la.eigh(matrix)
    if np.min(eigenvalues) <= tolerance:
        raise ValueError("matrix is not numerically positive definite")
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T


def unitarize(matrix: np.ndarray, form: np.ndarray) -> np.ndarray:
    """Conjugate an H-unitary matrix into an ordinary Euclidean unitary."""
    root = positive_square_root(form)
    return root @ matrix @ la.inv(root)


def burau_unitary(word: list[tuple[int, int]], omega: float) -> np.ndarray:
    """Return U_omega(word)=H^(1/2) beta_omega(word) H^(-1/2)."""
    s = np.exp(0.5j * omega)
    return unitarize(beta_word(word, s), positive_form(omega))


def elementary_unitaries(omega: float) -> tuple[np.ndarray, np.ndarray]:
    """Return U1(omega) and U2(omega)."""
    return burau_unitary([(1, 1)], omega), burau_unitary([(2, 1)], omega)


def ordered_products(omega: float) -> tuple[np.ndarray, np.ndarray]:
    """Return V12=U1 U2 and V21=U2 U1."""
    unitary_one, unitary_two = elementary_unitaries(omega)
    return unitary_one @ unitary_two, unitary_two @ unitary_one


def controlled_order_unitary(omega: float, phase: float = 0.0) -> np.ndarray:
    """Return diag(U1 U2, exp(i phase) U2 U1) on control and target."""
    order_twelve, order_twenty_one = ordered_products(omega)
    controlled = np.zeros((4, 4), dtype=complex)
    controlled[:2, :2] = order_twelve
    controlled[2:, 2:] = np.exp(1j * phase) * order_twenty_one
    return controlled


def rotation_z(angle: float) -> np.ndarray:
    """Return R_z(angle)=exp(-i angle Z/2)."""
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def rotation_y(angle: float) -> np.ndarray:
    """Return R_y(angle)=exp(-i angle Y/2)."""
    cosine, sine = np.cos(angle / 2.0), np.sin(angle / 2.0)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=complex)


def rx(angle: float) -> np.ndarray:
    """Return R_x(angle); compatibility utility for independent programs."""
    cosine = np.cos(angle / 2.0)
    sine = -1j * np.sin(angle / 2.0)
    return np.array([[cosine, sine], [sine, cosine]], dtype=complex)


def rz(angle: float) -> np.ndarray:
    """Return R_z(angle) under the historical name used by independent programs."""
    return rotation_z(angle)


def switch_unitary(
    first: np.ndarray, second: np.ndarray, phase: float = 0.0
) -> np.ndarray:
    """Return the legacy diag(BA,exp(i phase)AB) for independent programs.

    This preserves the original branch convention used by the security
    study. The manuscript reproduction uses controlled_order_unitary.
    """
    projector_zero = np.diag([1.0, 0.0])
    projector_one = np.diag([0.0, 1.0])
    return np.kron(projector_zero, second @ first) + np.exp(
        1j * phase
    ) * np.kron(projector_one, first @ second)


def euler_zyz(unitary: np.ndarray) -> tuple[float, float, float, float]:
    """Return eta,a,b,c with U=exp(i eta) R_z(a) R_y(b) R_z(c).

    The angles are chosen pointwise; a continuous global choice is not
    asserted. Diagonal and antidiagonal matrices use separate formulas,
    since the phase of a zero entry is undefined.
    """
    matrix = np.asarray(unitary, dtype=complex)
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
        raise ValueError("unitary must be a finite 2-by-2 matrix")
    if la.norm(matrix.conj().T @ matrix - np.eye(2)) > 1e-9:
        raise ValueError("matrix is not numerically unitary")

    eta = float(np.angle(la.det(matrix)) / 2.0)
    special_unitary = np.exp(-1j * eta) * matrix
    u, v = special_unitary[0, 0], special_unitary[1, 0]
    zero_tolerance = 32.0 * np.finfo(float).eps
    if abs(v) <= zero_tolerance:
        a, b, c = -2.0 * np.angle(u), 0.0, 0.0
    elif abs(u) <= zero_tolerance:
        a, b, c = 2.0 * np.angle(v), np.pi, 0.0
    else:
        b = 2.0 * np.arctan2(abs(v), abs(u))
        a = np.angle(v) - np.angle(u)
        c = -np.angle(v) - np.angle(u)
    return float(eta), float(a), float(b), float(c)


def reconstruct_zyz(angles: tuple[float, float, float, float]) -> np.ndarray:
    """Construct U from the four angles returned by euler_zyz."""
    eta, a, b, c = angles
    return np.exp(1j * eta) * rotation_z(a) @ rotation_y(b) @ rotation_z(c)


def matrix_order_witness(first: np.ndarray, second: np.ndarray) -> float:
    """Return the trace witness of two 2-by-2 unitary order products.

    The Frobenius norm of the traceless part is equivalent to
    sqrt(1-|tr(first^dagger second)|^2/4)/2, and avoids subtracting
    nearly equal numbers when the witness is close to zero.
    """
    relative = first.conj().T @ second
    traceless = relative - 0.5 * np.trace(relative) * np.eye(2)
    return float(la.norm(traceless) / (2.0 * np.sqrt(2.0)))


def _covering_arc(unitary: np.ndarray) -> float:
    """Length of the shortest closed arc containing a unitary's spectrum."""
    angles = np.sort(np.mod(np.angle(la.eigvals(unitary)), TWO_PI))
    gaps = np.concatenate((np.diff(angles), [TWO_PI - angles[-1] + angles[0]]))
    return float(np.clip(TWO_PI - np.max(gaps), 0.0, TWO_PI))


def helstrom_unitary_success(first: np.ndarray, second: np.ndarray) -> float:
    """Discrimination utility retained for independent follow-on programs."""
    relative = first.conj().T @ second
    capped_arc = min(_covering_arc(relative), np.pi)
    return 0.5 * (1.0 + np.sin(capped_arc / 2.0))


def exact_order_witness(omega: float) -> float:
    """Closed form for the braid order trace witness on Omega_+."""
    if definiteness_sign(omega) is None:
        raise ValueError("omega is outside the Squier definiteness region")
    cosine = np.cos(omega)
    radicand = (0.5 + cosine) * (1.5 - cosine)
    # The domain check excludes nonunitary specializations; this only clips
    # possible roundoff at an allowed phase very close to a boundary.
    return float(0.5 * np.sqrt(max(0.0, radicand)))


def _construction_diagnostics() -> dict[str, float | int]:
    """Check Euler coordinate endpoints and the seventh-root examples."""
    euler_cases = [(0.0, 0.0, 0.0, 0.0), (np.pi, 0.0, 0.0, 0.0)]
    for eta in (0.0, 0.371, np.pi / 2.0 - 1e-12, np.pi / 2.0 + 1e-12):
        for b in (0.0, 1e-12, 0.7, np.pi - 1e-12, np.pi):
            euler_cases.append((eta, 0.9, b, -0.4))
    endpoint_error = max(
        la.norm(reconstruct_zyz(euler_zyz(matrix)) - matrix)
        for matrix in (reconstruct_zyz(angles) for angles in euler_cases)
    )

    boundary_phases = (
        1e-8, INNER_LEFT - 1e-7, INNER_RIGHT + 1e-7, TWO_PI - 1e-8
    )
    boundary_error = 0.0
    boundary_unitary_error = 0.0
    for omega in boundary_phases:
        for unitary in elementary_unitaries(omega):
            boundary_error = max(
                boundary_error, la.norm(reconstruct_zyz(euler_zyz(unitary)) - unitary)
            )
            boundary_unitary_error = max(
                boundary_unitary_error,
                la.norm(unitary.conj().T @ unitary - np.eye(2)),
            )

    diagnostics = {
        "euler_coordinate_test_matrices": len(euler_cases),
        "max_euler_coordinate_endpoint_error": float(endpoint_error),
        "near_boundary_phase_tests": len(boundary_phases),
        "max_near_boundary_euler_error": float(boundary_error),
        "max_near_boundary_unitary_error": float(boundary_unitary_error),
    }
    for k in (1, 2, 3):
        omega = TWO_PI * k / 7.0
        s = np.exp(0.5j * omega)
        beta_one, beta_two = beta_generator(1, s), beta_generator(2, s)
        relative = la.solve(beta_one @ beta_two, beta_two @ beta_one)
        eigenvalues = la.eigvalsh(squier_form(omega))
        diagnostics[f"root7_k{k}_det_J"] = float(la.det(squier_form(omega)).real)
        diagnostics[f"root7_k{k}_commutator_trace"] = float(np.trace(relative).real)
        diagnostics[f"root7_k{k}_positive_eigenvalues"] = int(np.sum(eigenvalues > 0))
        diagnostics[f"root7_k{k}_negative_eigenvalues"] = int(np.sum(eigenvalues < 0))
        diagnostics[f"root7_k{k}_generator_order14_error"] = float(max(
            la.norm(la.matrix_power(beta, 14) - np.eye(2))
            for beta in (beta_one, beta_two)
        ))
        assert diagnostics[f"root7_k{k}_positive_eigenvalues"] == (2 if k < 3 else 1)
        assert diagnostics[f"root7_k{k}_negative_eigenvalues"] == (0 if k < 3 else 1)
        assert abs(np.trace(relative) - (1.0 - 2.0 * np.cos(omega))) < 1e-12
        assert diagnostics[f"root7_k{k}_generator_order14_error"] < 1e-12
    assert diagnostics["root7_k3_commutator_trace"] > 2.0
    assert endpoint_error < 1e-12
    assert boundary_error < 1e-9
    assert boundary_unitary_error < 1e-9

    invalid_phases = (
        -0.1, 0.0, INNER_LEFT, np.pi, INNER_RIGHT, TWO_PI, TWO_PI + 0.1,
        np.nan, np.inf,
    )
    rejections = 0
    for omega in invalid_phases:
        for function in (positive_form, exact_order_witness):
            try:
                function(omega)
            except ValueError:
                rejections += 1
            else:
                raise AssertionError(f"{function.__name__} accepted invalid phase {omega}")
    diagnostics["rejected_invalid_phase_calls"] = rejections
    return diagnostics


def _format_phase_axis(axis: plt.Axes) -> None:
    axis.set_xlim(0.0, TWO_PI)
    axis.set_xticks([0.0, INNER_LEFT, INNER_RIGHT, TWO_PI])
    axis.set_xticklabels([r"$0$", r"$2\pi/3$", r"$4\pi/3$", r"$2\pi$"])
    axis.set_xlabel(r"$\omega$")
    axis.axvspan(0.0, INNER_LEFT, color="#2ca02c", alpha=0.07)
    axis.axvspan(INNER_RIGHT, TWO_PI, color="#2ca02c", alpha=0.07)
    for boundary in (INNER_LEFT, INNER_RIGHT):
        axis.axvline(boundary, color="0.55", linestyle=":", linewidth=0.9)


def run_verification(
    *,
    grid_points: int = 6001,
    boundary_margin: float = 1e-4,
    save_figure: bool = True,
    show_figure: bool = True,
    figure_path: str | Path = "pics_burau/witness_gap_summary.png",
) -> dict[str, float | int]:
    """Verify the algebraic construction, its Euler gates, and its witness."""
    if grid_points < 4 or not 0.0 < boundary_margin < INNER_LEFT:
        raise ValueError("choose at least 4 samples and a margin inside Omega_+")
    omegas = np.linspace(boundary_margin, TWO_PI - boundary_margin, grid_points)
    valid = np.array(
        [definiteness_sign(float(value)) is not None for value in omegas]
    )

    lambda_minus = 2.0 * np.cos(omegas / 2.0) - 1.0
    lambda_plus = 2.0 * np.cos(omegas / 2.0) + 1.0
    residuals = {
        name: np.full(grid_points, np.nan)
        for name in (
            "form", "braid", "unitary", "euler", "controlled_order_unitary",
            "commutator_unitary",
            "commutator_trace", "commutator_determinant", "order_difference",
            "trace_witness_formula",
        )
    }
    numerical_witness = np.full(grid_points, np.nan)
    closed_witness = np.full(grid_points, np.nan)
    minimum_h_eigenvalue = np.inf
    minimum_order_difference = np.inf
    signature_error = 0.0
    signature_mismatches = 0
    identity = np.eye(2, dtype=complex)

    for position, omega in enumerate(omegas):
        form_eigenvalues = la.eigvalsh(squier_form(float(omega)))
        signature_error = max(
            signature_error,
            float(la.norm(form_eigenvalues - [lambda_minus[position], lambda_plus[position]])),
        )
        sign = definiteness_sign(float(omega))
        expected_signature = (2, 0) if sign == 1 else (0, 2) if sign == -1 else (1, 1)
        signature = (int(np.sum(form_eigenvalues > 0)), int(np.sum(form_eigenvalues < 0)))
        signature_mismatches += signature != expected_signature
        if not valid[position]:
            continue

        s = np.exp(0.5j * omega)
        form = positive_form(float(omega))
        minimum_h_eigenvalue = min(
            minimum_h_eigenvalue, float(np.min(la.eigvalsh(form)))
        )
        beta_one, beta_two = beta_generator(1, s), beta_generator(2, s)
        residuals["form"][position] = max(
            la.norm(beta.conj().T @ form @ beta - form)
            for beta in (beta_one, beta_two)
        )
        root = positive_square_root(form)
        inverse_root = la.inv(root)
        unitary_one, unitary_two = (
            root @ beta @ inverse_root for beta in (beta_one, beta_two)
        )
        residuals["unitary"][position] = max(
            la.norm(unitary.conj().T @ unitary - identity)
            for unitary in (unitary_one, unitary_two)
        )
        residuals["euler"][position] = max(
            la.norm(reconstruct_zyz(euler_zyz(unitary)) - unitary)
            for unitary in (unitary_one, unitary_two)
        )
        residuals["braid"][position] = la.norm(
            unitary_one @ unitary_two @ unitary_one
            - unitary_two @ unitary_one @ unitary_two
        )

        order_twelve = unitary_one @ unitary_two
        order_twenty_one = unitary_two @ unitary_one
        controlled = controlled_order_unitary(float(omega))
        residuals["controlled_order_unitary"][position] = la.norm(
            controlled.conj().T @ controlled - np.eye(4)
        )
        relative = order_twelve.conj().T @ order_twenty_one
        residuals["commutator_unitary"][position] = la.norm(
            relative.conj().T @ relative - identity
        )
        residuals["commutator_trace"][position] = abs(
            np.trace(relative) - (1.0 - 2.0 * np.cos(omega))
        )
        residuals["commutator_determinant"][position] = abs(la.det(relative) - 1.0)
        difference_norm = la.norm(order_twelve - order_twenty_one)
        minimum_order_difference = min(minimum_order_difference, difference_norm)
        residuals["order_difference"][position] = abs(
            difference_norm**2 - (2.0 + 4.0 * np.cos(omega))
        )
        numerical_witness[position] = matrix_order_witness(order_twelve, order_twenty_one)
        closed_witness[position] = exact_order_witness(float(omega))
        trace_formula = 0.5 * np.sqrt(max(0.0, 1.0 - abs(np.trace(relative))**2 / 4.0))
        residuals["trace_witness_formula"][position] = abs(
            numerical_witness[position] - trace_formula
        )

    diagnostics = {
        "grid_points": int(grid_points),
        "valid_grid_points": int(np.count_nonzero(valid)),
        "excluded_grid_points": int(np.count_nonzero(~valid)),
        "outer_endpoint_margin": float(boundary_margin),
        "first_sampled_omega": float(omegas[0]),
        "last_sampled_omega": float(omegas[-1]),
        "max_signature_eigenvalue_error": float(signature_error),
        "signature_mismatch_count": int(signature_mismatches),
        "minimum_sampled_H_eigenvalue": float(minimum_h_eigenvalue),
        "minimum_sampled_order_difference_norm": float(minimum_order_difference),
        "minimum_order_witness": float(np.nanmin(numerical_witness)),
        "maximum_order_witness": float(np.nanmax(numerical_witness)),
        "max_closed_form_error": float(np.nanmax(abs(numerical_witness - closed_witness))),
    }
    diagnostics.update({
        f"max_{name}_error": float(np.nanmax(values))
        for name, values in residuals.items()
    })
    for name, omega in (("pi_over_3", np.pi / 3.0), ("5pi_over_3", 5.0 * np.pi / 3.0)):
        diagnostics[f"order_witness_at_{name}"] = matrix_order_witness(*ordered_products(omega))
    diagnostics["max_special_point_witness_error"] = max(
        abs(diagnostics[f"order_witness_at_{name}"] - 0.5)
        for name in ("pi_over_3", "5pi_over_3")
    )
    diagnostics.update(_construction_diagnostics())

    assert diagnostics["minimum_sampled_H_eigenvalue"] > 0.0
    assert diagnostics["minimum_sampled_order_difference_norm"] > 0.0
    assert diagnostics["minimum_order_witness"] > 0.0
    assert diagnostics["signature_mismatch_count"] == 0
    assert diagnostics["max_signature_eigenvalue_error"] < 1e-12
    assert diagnostics["max_closed_form_error"] < 1e-10
    assert diagnostics["max_special_point_witness_error"] < 1e-12
    for name in residuals:
        assert diagnostics[f"max_{name}_error"] < 1e-9, (name, diagnostics[f"max_{name}_error"])

    figure, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    axes[0].plot(omegas, lambda_minus, label=r"$2\cos(\omega/2)-1$")
    axes[0].plot(omegas, lambda_plus, label=r"$2\cos(\omega/2)+1$")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("eigenvalue")
    axes[0].set_title(r"(a) Signature of $J(\omega)$")
    axes[0].legend(fontsize=8, frameon=False)

    error_floor = 1e-16
    for name, label in (("form", r"$H$ preservation"), ("braid", "braid relation"),
                        ("unitary", "unitarity"), ("euler", "Euler reconstruction")):
        axes[1].plot(omegas, np.maximum(residuals[name], error_floor), label=label)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-16, 1e-8)
    axes[1].set_ylabel("matrix norm residual")
    axes[1].set_title("(b) Numerical checks")
    axes[1].legend(fontsize=8, frameon=False)

    axes[2].plot(
        omegas, closed_witness, color="#3b6fb6", linewidth=2.2,
        label=r"$\mathcal{W}_{\rm NA}$: closed form",
    )
    marker_stride = max(1, grid_points // 24)
    axes[2].plot(
        omegas[::marker_stride], numerical_witness[::marker_stride], linestyle="none",
        marker="o", markersize=3.0, color="#214a80", label="matrix calculation",
    )
    axes[2].set_ylim(0.0, 0.52)
    axes[2].set_ylabel(r"$\mathcal{W}_{\rm NA}$")
    axes[2].set_title("(c) Braid order witness")
    axes[2].legend(fontsize=8, frameon=False)

    for axis in axes:
        _format_phase_axis(axis)
        axis.grid(alpha=0.18)
    figure.tight_layout()
    if save_figure:
        output_path = Path(figure_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=240, bbox_inches="tight")
    if show_figure:
        plt.show()
    else:
        plt.close(figure)
    return diagnostics


if __name__ == "__main__":
    results = run_verification()
    for name, value in results.items():
        print(f"{name}: {value:.12g}")
