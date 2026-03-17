# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""CZSO - Collatz-Zeta Spectral Operator experiment package."""

from .constants import (
    LAMBDA_Q, RIEMANN_ZEROS, PRIMES_50, PRIME_GAPS,
    REPRESENTATIVE_N, N_SHOTS, N_QUBITS, NUM_LAYERS,
)
from .collatz_oracle import (
    stopping_time, collatz_orbit, collatz_step, collatz_trajectory,
    batch_stopping_times, lambda_q_predicted_stopping_time,
    collatz_phase_angles,
)
from .czso_circuit import (
    build_czso_circuit, build_baseline_random_circuit,
    build_linear_topology_circuit,
)

__version__ = "1.0.0"
