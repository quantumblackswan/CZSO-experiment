#!/usr/bin/env python3
# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""Post-hoc analysis and figure regeneration from saved results.

Usage:
    python analyze_results.py data/czso_results_simulator_42.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from czso.constants import RIEMANN_ZEROS, N_QUBITS, LAMBDA_Q
from czso.collatz_oracle import stopping_time
from czso.analysis import (
    collatz_riemann_correlation, tripartite_mutual_info,
    extract_eigenvalues_from_counts,
)
from czso.zeta_encoding import gue_agreement_ks, normalized_spacings
from czso.plotting import (
    plot_correlation, plot_gue_spacing, plot_pair_correlation,
    plot_topology_comparison, plot_tripartite_info,
)


def main():
    parser = argparse.ArgumentParser(description="Analyze saved CZSO results")
    parser.add_argument("results_file", help="Path to JSON results file")
    parser.add_argument("--figures-dir", default="figures",
                        help="Output directory for figures")
    args = parser.parse_args()

    with open(args.results_file) as f:
        data = json.load(f)

    Path(args.figures_dir).mkdir(exist_ok=True)

    meta = data["metadata"]
    configs = data["configurations"]
    results = data["results"]
    raw_counts = data["raw_counts"]

    print("=" * 70)
    print("CZSO RESULTS ANALYSIS")
    print("=" * 70)
    print(f"  File:          {args.results_file}")
    print(f"  Mode:          {meta['mode']}")
    print(f"  Backend:       {meta['backend']}")
    print(f"  Configs:       {meta['n_configs']}")
    print(f"  Shots:         {meta['shots']}")
    print(f"  Lambda_Q:      {meta['lambda_Q']:.9f}")
    print()

    # Re-extract metrics
    ns = [c["n"] for c in configs]
    zero_indices = [c["zero_index"] for c in configs]

    # Correlation
    corr = collatz_riemann_correlation(ns, zero_indices, raw_counts)
    print(f"  r_CR           = {corr['r_CR']:.4f}  (p = {corr['p_value']:.2e})")

    # GUE
    all_eigs = []
    for counts in raw_counts:
        eigs = extract_eigenvalues_from_counts(counts, N_QUBITS)
        all_eigs.extend(eigs.tolist())
    combined_eigs = np.array(all_eigs)
    gue = gue_agreement_ks(combined_eigs)
    print(f"  GUE agreement  = {gue['agreement_pct']:.1f}%  (KS p = {gue['p_value']:.4f})")

    # I_3
    I3_values = []
    for counts in raw_counts:
        I3_values.append(tripartite_mutual_info(counts, N_QUBITS))
    I3_mean = np.mean(I3_values)
    I3_std = np.std(I3_values)
    print(f"  I_3            = {I3_mean:.2f} +/- {I3_std:.2f} bits")
    print(f"  I_3 theory     = {np.log2(12):.3f} bits")

    # Stopping time statistics
    st_all = [stopping_time(n) for n in ns]
    print(f"\n  Stopping times: min={min(st_all)}, max={max(st_all)}, "
          f"mean={np.mean(st_all):.1f}")

    # Lambda_Q predicted vs actual
    from czso.collatz_oracle import lambda_q_predicted_stopping_time
    predicted = [lambda_q_predicted_stopping_time(n) for n in ns]
    pred_corr = np.corrcoef(st_all, predicted)[0, 1]
    print(f"  Lambda_Q prediction correlation: {pred_corr:.4f}")

    # Figures
    print("\nRegenerating figures...")
    fd = args.figures_dir
    plot_correlation(ns, zero_indices, corr["r_CR"],
                     save_path=f"{fd}/fig1_correlation.png")
    plot_gue_spacing(combined_eigs, gue["agreement_pct"],
                     save_path=f"{fd}/fig2_gue_spacing.png")
    plot_pair_correlation(combined_eigs,
                          save_path=f"{fd}/fig3_pair_correlation.png")
    plot_tripartite_info(I3_values,
                          save_path=f"{fd}/fig5_I3.png")

    if "topology_comparison" in data and len(data["topology_comparison"]) > 1:
        plot_topology_comparison(data["topology_comparison"],
                                  save_path=f"{fd}/fig4_topology.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
