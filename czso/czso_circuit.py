# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""
9-qubit triangle-topology CZSO circuit builder.

Constructs the quantum circuit described in the PRL paper:
  - 3 registers of 3 qubits each (Collatz, Riemann, Prime-gap)
  - Triangle entanglement topology (CX chains closing a loop)
  - 12 layers, 47 total gates
  - lambda_Q phase coupling between registers
"""

from __future__ import annotations

import math
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

from .constants import LAMBDA_Q, NUM_LAYERS
from .collatz_oracle import prepare_collatz_register
from .zeta_encoding import prepare_riemann_register, prepare_prime_gap_register


def _triangle_entanglement(qc: QuantumCircuit,
                           q_c: list[int], q_r: list[int], q_g: list[int],
                           layer: int) -> None:
    """
    Apply one layer of triangle entanglement.

    Topology:
        Collatz[2] --CX--> Riemann[0]
        Riemann[2] --CX--> PrimeGap[0]
        PrimeGap[2] --CX--> Collatz[0]    <-- closes the triangle
    """
    phase = LAMBDA_Q * (layer + 1) / NUM_LAYERS

    # Collatz -> Riemann bridge
    qc.cx(q_c[2], q_r[0])
    qc.rz(phase, q_r[0])

    # Riemann -> PrimeGap bridge
    qc.cx(q_r[2], q_g[0])
    qc.rz(phase * math.pi, q_g[0])

    # PrimeGap -> Collatz bridge (closes triangle)
    qc.cx(q_g[2], q_c[0])
    qc.rz(phase * LAMBDA_Q, q_c[0])


def _intra_register_layer(qc: QuantumCircuit, qubits: list[int],
                          phase: float) -> None:
    """Apply intra-register entanglement (GHZ-like chain)."""
    for i in range(len(qubits) - 1):
        qc.cx(qubits[i], qubits[i + 1])
    qc.rz(phase, qubits[-1])


def build_czso_circuit(
    collatz_n: int,
    zero_index: int,
    num_layers: int = NUM_LAYERS,
    measure: bool = True,
    topology: str = "triangle",
) -> QuantumCircuit:
    """
    Build the full 9-qubit CZSO circuit.

    Parameters
    ----------
    collatz_n : int
        Starting integer for the Collatz orbit.
    zero_index : int
        Index into RIEMANN_ZEROS for the Riemann register.
    num_layers : int
        Number of entanglement layers (default: 12).
    measure : bool
        Whether to add measurement gates.
    topology : str
        "triangle" (default), "linear", "star", or "random".

    Returns
    -------
    QuantumCircuit with 9 qubits and (optionally) 9 classical bits.
    """
    q_c = QuantumRegister(3, name="collatz")
    q_r = QuantumRegister(3, name="riemann")
    q_g = QuantumRegister(3, name="primegap")

    if measure:
        cr = ClassicalRegister(9, name="meas")
        qc = QuantumCircuit(q_c, q_r, q_g, cr)
    else:
        qc = QuantumCircuit(q_c, q_r, q_g)

    # --- State preparation ---
    prepare_collatz_register(qc, list(range(0, 3)), collatz_n)
    prepare_riemann_register(qc, list(range(3, 6)), zero_index)
    prepare_prime_gap_register(qc, list(range(6, 9)))

    qc.barrier()

    # --- Entanglement layers ---
    q_c_idx = list(range(0, 3))
    q_r_idx = list(range(3, 6))
    q_g_idx = list(range(6, 9))

    for layer in range(num_layers):
        # Intra-register entanglement
        phase = LAMBDA_Q * (layer + 1) / num_layers
        _intra_register_layer(qc, q_c_idx, phase)
        _intra_register_layer(qc, q_r_idx, phase * math.pi)
        _intra_register_layer(qc, q_g_idx, phase * LAMBDA_Q)

        # Inter-register entanglement (topology-dependent)
        if topology == "triangle":
            _triangle_entanglement(qc, q_c_idx, q_r_idx, q_g_idx, layer)
        elif topology == "linear":
            # Only Collatz -> Riemann -> PrimeGap (no loop closure)
            qc.cx(q_c_idx[2], q_r_idx[0])
            qc.rz(phase, q_r_idx[0])
            qc.cx(q_r_idx[2], q_g_idx[0])
            qc.rz(phase, q_g_idx[0])
        elif topology == "star":
            # Riemann center: connects to both Collatz and PrimeGap
            qc.cx(q_r_idx[1], q_c_idx[1])
            qc.rz(phase, q_c_idx[1])
            qc.cx(q_r_idx[1], q_g_idx[1])
            qc.rz(phase, q_g_idx[1])
        elif topology == "random":
            import random
            # Random CX between registers (control experiment)
            all_q = q_c_idx + q_r_idx + q_g_idx
            rng = random.Random(layer + 17)
            a, b = rng.sample(all_q, 2)
            qc.cx(a, b)
            qc.rz(phase, b)

        if layer < num_layers - 1:
            qc.barrier()

    # --- Measurement ---
    if measure:
        qc.barrier()
        qc.measure(list(range(9)), list(range(9)))

    return qc


def build_topology_comparison(
    collatz_n: int,
    zero_index: int,
    num_layers: int = NUM_LAYERS,
) -> dict[str, QuantumCircuit]:
    """Build circuits for all four topologies for comparison."""
    return {
        topo: build_czso_circuit(collatz_n, zero_index, num_layers,
                                 measure=True, topology=topo)
        for topo in ("triangle", "linear", "star", "random")
    }


def build_linear_topology_circuit(collatz_n: int, zero_index: int,
                                  measure: bool = True) -> QuantumCircuit:
    """Build a CZSO circuit with linear (non-triangle) topology."""
    return build_czso_circuit(collatz_n, zero_index, measure=measure,
                              topology="linear")


def build_baseline_random_circuit(measure: bool = True) -> QuantumCircuit:
    """Build a random 9-qubit baseline circuit (control experiment)."""
    return build_czso_circuit(27, 0, measure=measure, topology="random")
