# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""
Riemann zeta zero encoding and GUE statistical analysis.

Provides quantum state preparation for Riemann register, nearest-neighbor
spacing analysis, GUE agreement metrics, and Montgomery pair correlation.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import stats as sp_stats
from qiskit import QuantumCircuit

from .constants import RIEMANN_ZEROS, PRIMES_50, LAMBDA_Q


# ---- Riemann register state preparation ------------------------------------

def riemann_amplitudes(gamma_or_index, num_qubits: int = 3) -> np.ndarray:
    """
    Compute amplitudes encoding a Riemann zero and its neighbors.

    Accepts either a float (gamma value) or an int (index into RIEMANN_ZEROS).
    Uses prime-gap weights: amplitude_k ~ 1/log(p_k) * exp(i * gamma / p_k).
    """
    dim = 2 ** num_qubits
    if isinstance(gamma_or_index, (int, np.integer)):
        gamma = RIEMANN_ZEROS[int(gamma_or_index) % len(RIEMANN_ZEROS)]
    else:
        gamma = float(gamma_or_index)

    amps = np.zeros(dim, dtype=complex)
    for k in range(dim):
        p = PRIMES_50[k % len(PRIMES_50)]
        weight = 1.0 / math.log(p)
        phase = gamma / p
        amps[k] = weight * np.exp(1j * phase)

    norm = np.linalg.norm(amps)
    if norm > 1e-15:
        amps /= norm
    return amps


def prepare_riemann_register(qc: QuantumCircuit, qubits: list[int],
                             zero_index: int) -> None:
    """Prepare |psi_R(gamma_m)> on the given qubits."""
    amps = riemann_amplitudes(zero_index, num_qubits=len(qubits))
    qc.initialize(amps.tolist(), qubits, normalize=True)


# ---- Prime-gap register ---------------------------------------------------

def prime_gap_amplitudes(num_qubits: int = 3) -> np.ndarray:
    """
    Encode normalized prime gaps as amplitudes.

    gap_k = p_{k+1} - p_k, amplitude_k ~ sqrt(gap_k).
    """
    dim = 2 ** num_qubits
    gaps = []
    for k in range(min(dim, len(PRIMES_50) - 1)):
        gaps.append(float(PRIMES_50[k + 1] - PRIMES_50[k]))
    while len(gaps) < dim:
        gaps.append(2.0)  # pad with twin-prime gap

    amps = np.sqrt(np.array(gaps, dtype=float))
    norm = np.linalg.norm(amps)
    if norm > 1e-15:
        amps /= norm
    return amps.astype(complex)


def prepare_prime_gap_register(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Prepare |psi_G> on the given qubits."""
    amps = prime_gap_amplitudes(num_qubits=len(qubits))
    qc.initialize(amps.tolist(), qubits, normalize=True)


# ---- GUE analysis ----------------------------------------------------------

def normalized_spacings(eigenvalues: np.ndarray) -> np.ndarray:
    """Compute normalized nearest-neighbor spacings from eigenvalues."""
    evals = np.sort(np.real(eigenvalues))
    spacings = np.diff(evals)
    spacings = spacings[spacings > 1e-12]
    if len(spacings) == 0:
        return np.array([0.0])
    mean_s = np.mean(spacings)
    if mean_s > 1e-15:
        spacings = spacings / mean_s
    return spacings


def wigner_surmise_gue(s: np.ndarray) -> np.ndarray:
    """GUE Wigner surmise: P(s) = (32/pi^2) * s^2 * exp(-4s^2/pi)."""
    return (32.0 / math.pi ** 2) * s ** 2 * np.exp(-4.0 * s ** 2 / math.pi)


def gue_agreement(eigenvalues: np.ndarray) -> dict:
    """
    Test eigenvalue spacings against GUE Wigner surmise.

    Returns dict with KS statistic, p-value, and agreement percentage.
    """
    spacings = normalized_spacings(eigenvalues)
    if len(spacings) < 3:
        return {"ks_stat": 1.0, "p_value": 0.0, "agreement_pct": 0.0}

    # CDF of GUE Wigner surmise (numerical integration)
    def gue_cdf(x):
        from scipy.integrate import quad
        if x <= 0:
            return 0.0
        val, _ = quad(lambda s: wigner_surmise_gue(np.array([s]))[0], 0, x)
        return min(val, 1.0)

    cdf_vals = np.array([gue_cdf(s) for s in np.sort(spacings)])
    ecdf = np.arange(1, len(spacings) + 1) / len(spacings)
    ks_stat = np.max(np.abs(ecdf - cdf_vals))

    # Approximate p-value from KS distribution
    n = len(spacings)
    p_value = float(sp_stats.kstwobign.sf(ks_stat * math.sqrt(n)))

    agreement_pct = max(0.0, (1.0 - ks_stat) * 100.0)

    return {
        "ks_stat": float(ks_stat),
        "ks_statistic": float(ks_stat),
        "p_value": p_value,
        "agreement_pct": agreement_pct,
    }


# Alias used by runner/tests
gue_agreement_ks = gue_agreement


# ---- Montgomery pair correlation -------------------------------------------

def montgomery_pair_correlation(spacings: np.ndarray,
                                n_bins: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute empirical pair correlation function R_2(s) from spacings.

    Returns (bin_centers, histogram_values).
    """
    spacings = spacings[spacings > 1e-12]
    if len(spacings) < 2:
        return np.array([1.0]), np.array([1.0])

    s_max = min(spacings.max(), 4.0)
    bins = np.linspace(0, s_max, n_bins + 1)
    hist, edges = np.histogram(spacings, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def pair_correlation_theory(s: np.ndarray) -> np.ndarray:
    """Montgomery pair correlation: R_2(s) = 1 - (sin(pi*s)/(pi*s))^2."""
    result = np.ones_like(s)
    mask = np.abs(s) > 1e-10
    sinc = np.sin(math.pi * s[mask]) / (math.pi * s[mask])
    result[mask] = 1.0 - sinc ** 2
    return result


def nearest_neighbor_spacing_ratios(eigenvalues: np.ndarray) -> np.ndarray:
    """
    Compute r-statistics: r_k = min(s_k, s_{k+1}) / max(s_k, s_{k+1}).
    GUE predicts <r> ~ 0.5307.
    """
    evals = np.sort(np.real(eigenvalues))
    spacings = np.diff(evals)
    spacings = spacings[spacings > 1e-12]
    if len(spacings) < 2:
        return np.array([])
    r = np.minimum(spacings[:-1], spacings[1:]) / np.maximum(spacings[:-1], spacings[1:])
    return r
