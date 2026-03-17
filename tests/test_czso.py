#!/usr/bin/env python3
# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the CZSO experiment."""

import numpy as np
import pytest

from czso.constants import LAMBDA_Q, RIEMANN_ZEROS, PRIMES_50, PRIME_GAPS
from czso.collatz_oracle import (
    collatz_step, collatz_trajectory, stopping_time,
    batch_stopping_times, lambda_q_predicted_stopping_time,
    collatz_phase_angles,
)
from czso.zeta_encoding import (
    riemann_amplitudes, normalized_spacings, wigner_surmise_gue,
    gue_agreement_ks, pair_correlation_theory,
)
from czso.czso_circuit import (
    build_czso_circuit, build_baseline_random_circuit,
    build_linear_topology_circuit,
)
from czso.analysis import (
    von_neumann_entropy, tripartite_mutual_info,
    extract_eigenvalues_from_counts,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    def test_lambda_q_value(self):
        expected = 1.0 - 6.0 / (np.pi ** 2)
        assert abs(LAMBDA_Q - expected) < 1e-12

    def test_lambda_q_approximate(self):
        assert abs(LAMBDA_Q - 0.341635) < 1e-4

    def test_riemann_zeros_count(self):
        assert len(RIEMANN_ZEROS) == 100

    def test_first_zero(self):
        assert abs(RIEMANN_ZEROS[0] - 14.134725) < 1e-4

    def test_zeros_sorted(self):
        assert np.all(np.diff(RIEMANN_ZEROS) > 0)

    def test_primes_count(self):
        assert len(PRIMES_50) == 50

    def test_primes_sorted(self):
        assert np.all(np.diff(PRIMES_50) > 0)

    def test_prime_gaps(self):
        assert len(PRIME_GAPS) == 49
        assert PRIME_GAPS[0] == 1  # 3 - 2


# ---------------------------------------------------------------------------
# Collatz oracle
# ---------------------------------------------------------------------------

class TestCollatz:
    def test_step_even(self):
        assert collatz_step(10) == 5

    def test_step_odd(self):
        assert collatz_step(7) == 22

    def test_trajectory_27(self):
        traj = collatz_trajectory(27)
        assert traj[0] == 27
        assert traj[-1] == 1
        assert len(traj) == 112  # S(27) = 111

    def test_stopping_time_1(self):
        assert stopping_time(1) == 0

    def test_stopping_time_27(self):
        assert stopping_time(27) == 111

    def test_batch_stopping_times(self):
        st = batch_stopping_times([1, 2, 3, 4])
        assert list(st) == [0, 1, 7, 2]

    def test_lambda_q_prediction_monotonic(self):
        """Lambda-Q prediction should generally increase with n."""
        vals = [lambda_q_predicted_stopping_time(n) for n in [10, 100, 1000]]
        assert vals[0] < vals[1] < vals[2]

    def test_phase_angles_length(self):
        phases = collatz_phase_angles(27)
        assert len(phases) == stopping_time(27) + 1


# ---------------------------------------------------------------------------
# Zeta encoding
# ---------------------------------------------------------------------------

class TestZetaEncoding:
    def test_riemann_amplitudes_normalized(self):
        amps = riemann_amplitudes(RIEMANN_ZEROS[0])
        assert abs(np.linalg.norm(amps) - 1.0) < 1e-10

    def test_wigner_surmise_normalization(self):
        """Wigner surmise should integrate to ~1."""
        from scipy.integrate import quad
        result, _ = quad(wigner_surmise_gue, 0, 10)
        assert abs(result - 1.0) < 0.01

    def test_normalized_spacings_positive(self):
        vals = np.array([1, 3, 6, 10, 15])
        sp = normalized_spacings(vals)
        assert np.all(sp >= 0)

    def test_pair_correlation_at_zero(self):
        """R_2(0) = 0 (level repulsion)."""
        assert abs(pair_correlation_theory(np.array([0.001]))[0]) < 0.01

    def test_pair_correlation_at_large_s(self):
        """R_2(s) -> 1 for large s."""
        assert abs(pair_correlation_theory(np.array([10.0]))[0] - 1.0) < 0.01


# ---------------------------------------------------------------------------
# Circuit construction
# ---------------------------------------------------------------------------

class TestCircuits:
    def test_czso_circuit_qubits(self):
        qc = build_czso_circuit(27, 0)
        assert qc.num_qubits == 9

    def test_czso_circuit_has_measurements(self):
        qc = build_czso_circuit(27, 0, measure=True)
        ops = [instr.operation.name for instr in qc.data]
        assert "measure" in ops

    def test_czso_no_measure(self):
        qc = build_czso_circuit(27, 0, measure=False)
        ops = [instr.operation.name for instr in qc.data]
        assert "measure" not in ops

    def test_baseline_random_circuit(self):
        qc = build_baseline_random_circuit()
        assert qc.num_qubits == 9

    def test_linear_topology_circuit(self):
        qc = build_linear_topology_circuit(27, 0)
        assert qc.num_qubits == 9

    def test_circuit_runs_on_simulator(self):
        """Smoke test: circuit executes without errors."""
        from qiskit_aer import AerSimulator
        from qiskit import transpile

        qc = build_czso_circuit(27, 0, measure=True)
        backend = AerSimulator()
        t_qc = transpile(qc, backend=backend)
        result = backend.run(t_qc, shots=100).result()
        counts = result.get_counts()
        assert sum(counts.values()) == 100


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

class TestAnalysis:
    def test_von_neumann_entropy_uniform(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert abs(von_neumann_entropy(p) - 2.0) < 1e-10

    def test_von_neumann_entropy_pure(self):
        p = np.array([1.0, 0.0, 0.0, 0.0])
        assert abs(von_neumann_entropy(p) - 0.0) < 1e-10

    def test_extract_eigenvalues(self):
        counts = {"000000000": 100, "111111111": 100, "101010101": 50}
        eigs = extract_eigenvalues_from_counts(counts, 9)
        assert len(eigs) > 0

    def test_tripartite_mutual_info_type(self):
        # Synthetic uniform counts
        counts = {format(i, "09b"): 16 for i in range(512)}
        I3 = tripartite_mutual_info(counts, 9)
        assert isinstance(I3, float)


# ---------------------------------------------------------------------------
# No secrets check
# ---------------------------------------------------------------------------

class TestNoSecrets:
    """Verify no API keys or tokens are present in source code."""

    def _check_file(self, filepath):
        with open(filepath) as f:
            content = f.read().lower()
        forbidden = [
            "ibm_quantum_token", "qiskit_ibm_token=", "api_key=",
            "token=", "secret=", "password=",
        ]
        for keyword in forbidden:
            # Allow environment variable references like os.environ.get("...")
            lines = content.split("\n")
            for line in lines:
                if keyword in line and "environ" not in line and "#" not in line.split(keyword)[0]:
                    if "test" not in line and "forbidden" not in line and "check" not in line:
                        pytest.fail(f"Possible secret in {filepath}: {keyword}")

    def test_no_secrets_in_runner(self):
        self._check_file("run_experiment.py")

    def test_no_secrets_in_constants(self):
        self._check_file("czso/constants.py")
