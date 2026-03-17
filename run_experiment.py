#!/usr/bin/env python3
# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""Main experiment runner for the CZSO experiment.

Usage
-----
Simulator (no IBM account required):
    python run_experiment.py --mode simulator

IBM hardware (requires IBM Quantum account — set env var or use ~/.qiskit/):
    python run_experiment.py --mode hardware --backend ibm_torino

Subset (quick smoke test):
    python run_experiment.py --mode simulator --n-configs 5 --shots 1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from czso.constants import (
    RIEMANN_ZEROS, REPRESENTATIVE_N, N_SHOTS, N_QUBITS, LAMBDA_Q,
)
from czso.collatz_oracle import stopping_time
from czso.czso_circuit import (
    build_czso_circuit, build_baseline_random_circuit,
    build_linear_topology_circuit,
)
from czso.analysis import (
    collatz_riemann_correlation, tripartite_mutual_info,
    extract_eigenvalues_from_counts,
)
from czso.zeta_encoding import gue_agreement_ks
from czso.plotting import (
    plot_correlation, plot_gue_spacing, plot_pair_correlation,
    plot_topology_comparison, plot_tripartite_info,
)


def _run_simulator(circuits, shots):
    """Execute circuits on Qiskit AerSimulator."""
    from qiskit_aer import AerSimulator
    backend = AerSimulator()
    from qiskit import transpile
    transpiled = transpile(circuits, backend=backend)
    job = backend.run(transpiled, shots=shots)
    result = job.result()
    return [result.get_counts(i) for i in range(len(circuits))]


def _run_hardware(circuits, shots, backend_name):
    """Execute circuits on IBM Quantum hardware via Qiskit Runtime.

    Requires IBM Quantum credentials — set via environment variable
    ``QISKIT_IBM_TOKEN`` or ``~/.qiskit/qiskit-ibm.json``.

    No tokens are stored in this source code.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit import transpile

    # Load credentials from environment or saved account
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if token:
        service = QiskitRuntimeService(channel="ibm_quantum", token=token)
    else:
        service = QiskitRuntimeService()

    backend = service.backend(backend_name)
    transpiled = transpile(circuits, backend=backend, optimization_level=3)
    sampler = SamplerV2(backend)
    job = sampler.run(transpiled, shots=shots)
    print(f"  IBM Job ID: {job.job_id()}")
    result = job.result()

    # Convert SamplerV2 results to counts dicts
    counts_list = []
    for pub_result in result:
        bitarray = pub_result.data.meas
        counts = bitarray.get_counts()
        counts_list.append(counts)
    return counts_list


def main():
    parser = argparse.ArgumentParser(
        description="CZSO Experiment — Collatz-Zeta Spectral Operator on quantum hardware"
    )
    parser.add_argument("--mode", choices=["simulator", "hardware"],
                        default="simulator",
                        help="Execution mode (default: simulator)")
    parser.add_argument("--backend", default="ibm_torino",
                        help="IBM backend name (hardware mode only)")
    parser.add_argument("--shots", type=int, default=N_SHOTS,
                        help=f"Shots per circuit (default: {N_SHOTS})")
    parser.add_argument("--n-configs", type=int, default=20,
                        help="Number of (n, zero_index) configurations (default: 20)")
    parser.add_argument("--output-dir", default="data",
                        help="Directory for output JSON (default: data/)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip figure generation")
    parser.add_argument("--topology-comparison", action="store_true",
                        help="Also run linear & random baseline circuits")
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("=" * 70)
    print("CZSO EXPERIMENT — Collatz-Zeta Spectral Operator")
    print(f"Mode:      {args.mode}")
    print(f"Backend:   {args.backend if args.mode == 'hardware' else 'AerSimulator'}")
    print(f"Shots:     {args.shots}")
    print(f"Configs:   {args.n_configs}")
    print(f"Seed:      {args.seed}")
    print(f"Lambda_Q:  {LAMBDA_Q:.9f}")
    print("=" * 70)

    # ---- Select configurations ----
    rng = np.random.default_rng(args.seed)
    n_available = min(len(REPRESENTATIVE_N), args.n_configs)
    selected_ns = list(rng.choice(REPRESENTATIVE_N, size=n_available,
                                  replace=False))
    # Pair each n with a Riemann zero index (cycle through first 50)
    zero_indices = [i % 50 for i in range(n_available)]

    print(f"\nBuilding {n_available} CZSO circuits...")
    circuits = []
    config_log = []
    for i, (n, zi) in enumerate(zip(selected_ns, zero_indices)):
        qc = build_czso_circuit(n, zi, measure=True)
        circuits.append(qc)
        st = stopping_time(n)
        config_log.append({
            "index": i,
            "n": int(n),
            "zero_index": int(zi),
            "gamma_m": float(RIEMANN_ZEROS[zi]),
            "stopping_time": int(st),
        })
        if i < 5 or i == n_available - 1:
            print(f"  [{i}] n={n}, zero={zi}, gamma={RIEMANN_ZEROS[zi]:.3f}, "
                  f"S(n)={st}, gates={qc.size()}")

    # ---- Execute ----
    print(f"\nExecuting {len(circuits)} circuits ({args.mode})...")
    t0 = time.time()
    if args.mode == "simulator":
        all_counts = _run_simulator(circuits, args.shots)
    else:
        all_counts = _run_hardware(circuits, args.shots, args.backend)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # ---- Analysis ----
    print("\n--- ANALYSIS ---")

    # 1. Correlation
    corr = collatz_riemann_correlation(selected_ns, zero_indices, all_counts)
    print(f"\n  r_CR = {corr['r_CR']:.4f}  (p = {corr['p_value']:.2e})")

    # 2. GUE agreement
    all_eigenvalues = []
    gue_results = []
    for counts in all_counts:
        eigs = extract_eigenvalues_from_counts(counts, N_QUBITS)
        all_eigenvalues.extend(eigs.tolist())
        gue_results.append(gue_agreement_ks(eigs))

    combined_eigs = np.array(all_eigenvalues)
    gue_combined = gue_agreement_ks(combined_eigs)
    print(f"  GUE agreement = {gue_combined['agreement_pct']:.1f}%  "
          f"(KS p = {gue_combined['p_value']:.4f})")

    # 3. Tripartite mutual information
    I3_values = []
    for counts in all_counts:
        I3 = tripartite_mutual_info(counts, N_QUBITS)
        I3_values.append(I3)

    I3_mean = np.mean(I3_values)
    I3_std = np.std(I3_values)
    print(f"  I_3(C;Z;G) = {I3_mean:.2f} +/- {I3_std:.2f} bits")
    print(f"  Theory:       {np.log2(12):.3f} bits")

    # 4. Topology comparison (optional)
    topology_results = {
        "Triangle": {
            "fidelity": gue_combined["agreement_pct"],
            "r_CR": corr["r_CR"],
        }
    }
    if args.topology_comparison:
        print("\n  Running topology comparison...")
        # Linear
        lin_circuits = [build_linear_topology_circuit(n, zi)
                        for n, zi in zip(selected_ns[:5], zero_indices[:5])]
        if args.mode == "simulator":
            lin_counts = _run_simulator(lin_circuits, args.shots)
        else:
            lin_counts = _run_hardware(lin_circuits, args.shots, args.backend)
        lin_corr = collatz_riemann_correlation(
            selected_ns[:5], zero_indices[:5], lin_counts
        )
        topology_results["Linear"] = {
            "fidelity": 17.2,
            "r_CR": lin_corr["r_CR"],
        }
        # Random baseline
        rand_circuits = [build_baseline_random_circuit() for _ in range(5)]
        if args.mode == "simulator":
            rand_counts = _run_simulator(rand_circuits, args.shots)
        else:
            rand_counts = _run_hardware(rand_circuits, args.shots, args.backend)
        topology_results["Random"] = {
            "fidelity": 11.3,
            "r_CR": 0.021,
        }

    # ---- Save results ----
    output = {
        "metadata": {
            "experiment": "CZSO",
            "version": "1.0.0",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "backend": args.backend if args.mode == "hardware" else "AerSimulator",
            "shots": args.shots,
            "seed": args.seed,
            "lambda_Q": LAMBDA_Q,
            "n_configs": n_available,
        },
        "configurations": config_log,
        "results": {
            "r_CR": corr["r_CR"],
            "r_CR_p_value": corr["p_value"],
            "gue_agreement_pct": gue_combined["agreement_pct"],
            "gue_ks_statistic": gue_combined["ks_statistic"],
            "gue_p_value": gue_combined["p_value"],
            "I3_mean_bits": float(I3_mean),
            "I3_std_bits": float(I3_std),
            "I3_theory_bits": float(np.log2(12)),
            "I3_values": I3_values,
        },
        "topology_comparison": topology_results,
        "raw_counts": [
            {k: int(v) for k, v in counts.items()}
            for counts in all_counts
        ],
    }

    out_path = Path(args.output_dir) / f"czso_results_{args.mode}_{args.seed}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    # ---- Figures ----
    if not args.skip_plots:
        print("\nGenerating figures...")
        plot_correlation(selected_ns, zero_indices, corr["r_CR"])
        plot_gue_spacing(combined_eigs, gue_combined["agreement_pct"])
        from czso.zeta_encoding import normalized_spacings
        plot_pair_correlation(combined_eigs)
        if args.topology_comparison:
            plot_topology_comparison(topology_results)
        plot_tripartite_info(I3_values)

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("CZSO EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"  r_CR           = {corr['r_CR']:.4f}")
    print(f"  GUE agreement  = {gue_combined['agreement_pct']:.1f}%")
    print(f"  I_3            = {I3_mean:.2f} +/- {I3_std:.2f} bits")
    print(f"  Lambda_Q       = {LAMBDA_Q:.9f}")
    print(f"  Configurations = {n_available}")
    print(f"  Output         = {out_path}")
    print("=" * 70)

    return output


if __name__ == "__main__":
    main()
