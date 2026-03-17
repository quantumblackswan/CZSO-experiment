# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""
Collatz dynamics and quantum state preparation.

Provides classical Collatz orbit computation and quantum circuit construction
for encoding Collatz stopping-time sequences into a 3-qubit register.
"""

from __future__ import annotations

import math
import numpy as np
from qiskit import QuantumCircuit

from .constants import LAMBDA_Q


def collatz_step(n: int) -> int:
    """Single Collatz step: n -> n/2 if even, 3n+1 if odd."""
    return n // 2 if n % 2 == 0 else 3 * n + 1


def collatz_orbit(n: int, max_steps: int = 1000) -> list[int]:
    """Full Collatz orbit from n down to 1."""
    orbit = [n]
    current = n
    for _ in range(max_steps):
        if current == 1:
            break
        current = collatz_step(current)
        orbit.append(current)
    return orbit


def stopping_time(n: int, max_steps: int = 10000) -> int:
    """Number of steps for n to reach 1 under the Collatz map."""
    current = n
    for step in range(max_steps):
        if current == 1:
            return step
        current = collatz_step(current)
    return max_steps


# Alias used by runner/tests
collatz_trajectory = collatz_orbit


def batch_stopping_times(ns: list[int]) -> list[int]:
    """Compute stopping times for a list of integers."""
    return [stopping_time(n) for n in ns]


def lambda_q_predicted_stopping_time(n: int) -> float:
    """Predicted stopping time from lambda_Q: sigma(n) ~ (3/lambda_Q)*log(n)."""
    if n <= 1:
        return 0.0
    return (3.0 / LAMBDA_Q) * math.log(n) * (1.0 + 0.3 * math.log(max(math.log(n), 1.0)))


def collatz_phase_angles(n: int) -> list[float]:
    """Phase angles along the Collatz orbit: theta_k = lambda_Q * log2(C^k(n)/n)."""
    orbit = collatz_orbit(n)
    n0 = orbit[0]
    if n0 <= 0:
        return [0.0]
    return [LAMBDA_Q * math.log2(max(x, 1) / n0) for x in orbit]


def log_ratios(orbit: list[int]) -> list[float]:
    """Compute log2(C^k(n)/n) ratios along the orbit."""
    n0 = orbit[0]
    if n0 <= 0:
        return []
    return [math.log2(max(x, 1) / n0) for x in orbit[1:]]


def collatz_amplitudes(n: int, num_qubits: int = 3) -> np.ndarray:
    """
    Compute 2^num_qubits amplitudes encoding the Collatz orbit of n.

    The orbit is downsampled/padded to 2^num_qubits entries, then each
    entry is phase-weighted by lambda_Q * log2(C^k(n)/n). The resulting
    state vector is L2-normalized.
    """
    dim = 2 ** num_qubits
    orbit = collatz_orbit(n)
    ratios = log_ratios(orbit)

    # Pad or downsample to dim entries
    if len(ratios) == 0:
        ratios = [0.0]
    if len(ratios) >= dim:
        indices = np.linspace(0, len(ratios) - 1, dim, dtype=int)
        ratios = [ratios[i] for i in indices]
    else:
        ratios = ratios + [0.0] * (dim - len(ratios))

    phases = np.array([LAMBDA_Q * r for r in ratios])
    amps = np.exp(1j * phases)

    norm = np.linalg.norm(amps)
    if norm > 1e-15:
        amps /= norm
    return amps


def prepare_collatz_register(qc: QuantumCircuit, qubits: list[int],
                             n: int) -> None:
    """
    Append gates to qc that prepare the Collatz state |psi_C(n)> on
    the given qubits using Qiskit's initialize instruction.
    """
    amps = collatz_amplitudes(n, num_qubits=len(qubits))
    qc.initialize(amps.tolist(), qubits, normalize=True)
