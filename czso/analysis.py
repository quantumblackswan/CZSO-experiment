# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""
Post-measurement analysis routines.

Computes Pearson correlation r_CR, GUE agreement, tripartite mutual
information I_3, and extracts eigenvalues from measurement distributions.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import stats as sp_stats

from .constants import RIEMANN_ZEROS, LAMBDA_Q
from .collatz_oracle import stopping_time
from .zeta_encoding import normalized_spacings, gue_agreement


def counts_to_probabilities(counts: dict[str, int]) -> np.ndarray:
    """Convert Qiskit counts dict to a 512-element probability vector."""
    total = sum(counts.values())
    probs = np.zeros(512)
    for bitstring, count in counts.items():
        idx = int(bitstring.replace(" ", ""), 2)
        if idx < 512:
            probs[idx] = count / total
    return probs


def subsystem_density(probs: np.ndarray, qubits: list[int],
                      total_qubits: int = 9) -> np.ndarray:
    """
    Trace out all qubits except those in `qubits` to get a reduced
    probability distribution.
    """
    n_sub = len(qubits)
    dim_sub = 2 ** n_sub
    reduced = np.zeros(dim_sub)

    for idx in range(len(probs)):
        if probs[idx] < 1e-15:
            continue
        bits = format(idx, f"0{total_qubits}b")
        sub_bits = "".join(bits[total_qubits - 1 - q] for q in reversed(qubits))
        sub_idx = int(sub_bits, 2)
        reduced[sub_idx] += probs[idx]

    return reduced


def shannon_entropy(probs: np.ndarray) -> float:
    """Shannon entropy H(X) = -sum p_i log2(p_i), in bits."""
    p = probs[probs > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def tripartite_mutual_information(probs_9q: np.ndarray) -> float:
    """
    Compute I_3(C; Z; G) = H(C) + H(Z) + H(G)
                          - H(CZ) - H(CG) - H(ZG)
                          + H(CZG)

    where C = qubits [0,1,2], Z = [3,4,5], G = [6,7,8].
    """
    q_c = [0, 1, 2]
    q_z = [3, 4, 5]
    q_g = [6, 7, 8]

    # Single subsystems
    h_c = shannon_entropy(subsystem_density(probs_9q, q_c))
    h_z = shannon_entropy(subsystem_density(probs_9q, q_z))
    h_g = shannon_entropy(subsystem_density(probs_9q, q_g))

    # Pairwise
    h_cz = shannon_entropy(subsystem_density(probs_9q, q_c + q_z))
    h_cg = shannon_entropy(subsystem_density(probs_9q, q_c + q_g))
    h_zg = shannon_entropy(subsystem_density(probs_9q, q_z + q_g))

    # Full system
    h_czg = shannon_entropy(probs_9q)

    I3 = h_c + h_z + h_g - h_cz - h_cg - h_zg + h_czg
    return float(I3)


def extract_eigenvalues(probs: np.ndarray) -> np.ndarray:
    """
    Extract pseudo-eigenvalues from the measurement probability distribution.

    Interprets the probabilities as diagonal elements of a density matrix
    and returns their logarithmic spectrum (non-zero entries only).
    """
    p = probs[probs > 1e-15]
    evals = -np.log(p)
    return np.sort(evals)


def compute_pearson_correlation(collatz_ns: list[int],
                                zero_indices: list[int]) -> dict:
    """
    Compute Pearson r between normalized Collatz stopping times
    and Riemann zero heights.
    """
    st = np.array([stopping_time(n) for n in collatz_ns], dtype=float)
    gammas = np.array([RIEMANN_ZEROS[zi % len(RIEMANN_ZEROS)]
                       for zi in zero_indices])

    # Normalize both to [0, 1]
    st_norm = (st - st.min()) / max(st.max() - st.min(), 1e-15)
    g_norm = (gammas - gammas.min()) / max(gammas.max() - gammas.min(), 1e-15)

    r, p_value = sp_stats.pearsonr(st_norm, g_norm)
    return {
        "r_CR": float(r),
        "p_value": float(p_value),
        "n_points": len(st),
    }


def analyze_single_run(counts: dict[str, int],
                       collatz_n: int,
                       zero_index: int) -> dict:
    """
    Full analysis of a single circuit execution.

    Returns dict with I_3, eigenvalues, GUE metrics, and subsystem entropies.
    """
    probs = counts_to_probabilities(counts)

    I3 = tripartite_mutual_information(probs)
    eigenvalues = extract_eigenvalues(probs)
    gue = gue_agreement(eigenvalues)

    q_c_probs = subsystem_density(probs, [0, 1, 2])
    q_r_probs = subsystem_density(probs, [3, 4, 5])
    q_g_probs = subsystem_density(probs, [6, 7, 8])

    return {
        "collatz_n": collatz_n,
        "zero_index": zero_index,
        "gamma": RIEMANN_ZEROS[zero_index % len(RIEMANN_ZEROS)],
        "stopping_time": stopping_time(collatz_n),
        "I3_bits": I3,
        "gue_agreement_pct": gue["agreement_pct"],
        "gue_ks_stat": gue["ks_stat"],
        "gue_p_value": gue["p_value"],
        "H_collatz": shannon_entropy(q_c_probs),
        "H_riemann": shannon_entropy(q_r_probs),
        "H_primegap": shannon_entropy(q_g_probs),
        "H_total": shannon_entropy(probs),
        "n_eigenvalues": len(eigenvalues),
    }


# ---- Aliases used by runner and tests --------------------------------------

# Alias: von_neumann_entropy = shannon_entropy (classical limit)
von_neumann_entropy = shannon_entropy


def extract_eigenvalues_from_counts(counts: dict[str, int],
                                    n_qubits: int = 9) -> np.ndarray:
    """Extract pseudo-eigenvalues from Qiskit counts dict."""
    probs = counts_to_probabilities(counts)
    return extract_eigenvalues(probs)


def tripartite_mutual_info(counts: dict[str, int],
                           n_qubits: int = 9) -> float:
    """Compute I_3 directly from Qiskit counts dict."""
    probs = counts_to_probabilities(counts)
    return tripartite_mutual_information(probs)


def collatz_riemann_correlation(ns: list[int], zero_indices: list[int],
                                all_counts: list[dict] | None = None) -> dict:
    """
    Compute Pearson r_CR between Collatz stopping times and Riemann zeros.

    Optionally accepts measurement counts (unused — correlation is
    computed from the classical pairing, not measurement outcomes).
    """
    return compute_pearson_correlation(ns, zero_indices)
