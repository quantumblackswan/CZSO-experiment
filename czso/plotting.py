# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""Publication-quality plotting for the CZSO experiment."""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .constants import RIEMANN_ZEROS, LAMBDA_Q
from .collatz_oracle import stopping_time
from .zeta_encoding import (
    normalized_spacings, wigner_surmise_gue,
    montgomery_pair_correlation, pair_correlation_theory,
)


def plot_correlation(ns: list[int], zero_indices: list[int],
                     r_cr: float, save_path: str = "figures/fig1_correlation.png"
                     ) -> None:
    """Fig 1: Collatz stopping time vs Riemann zero magnitude scatter."""
    st = [stopping_time(n) for n in ns]
    gammas = [RIEMANN_ZEROS[zi] for zi in zero_indices]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(st, gammas, s=18, alpha=0.7, c="steelblue", edgecolors="k",
               linewidths=0.3)
    ax.set_xlabel("Collatz stopping time $S(n)$", fontsize=12)
    ax.set_ylabel(r"Riemann zero height $\gamma_m$", fontsize=12)
    ax.set_title(f"Collatz-Riemann correlation  $r_{{CR}}$ = {r_cr:.4f}",
                 fontsize=13)

    # Fit line
    z = np.polyfit(st, gammas, 1)
    x_fit = np.linspace(min(st), max(st), 100)
    ax.plot(x_fit, np.polyval(z, x_fit), "r--", lw=1.5, label="linear fit")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_gue_spacing(eigenvalues: np.ndarray, agreement_pct: float,
                     save_path: str = "figures/fig2_gue_spacing.png") -> None:
    """Fig 2: Measured nearest-neighbor spacing distribution vs GUE."""
    spacings = normalized_spacings(eigenvalues)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(spacings, bins=30, density=True, alpha=0.6, color="steelblue",
            edgecolor="k", linewidth=0.4, label="Measured")

    s = np.linspace(0, max(spacings.max(), 3.0), 200)
    ax.plot(s, wigner_surmise_gue(s), "r-", lw=2, label="GUE Wigner surmise")
    ax.set_xlabel("Normalized spacing $s$", fontsize=12)
    ax.set_ylabel("Probability density", fontsize=12)
    ax.set_title(f"Level spacing distribution — GUE agreement {agreement_pct:.1f}%",
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_pair_correlation(eigenvalues_or_spacings: np.ndarray,
                          save_path: str = "figures/fig3_pair_correlation.png"
                          ) -> None:
    """Fig 3: Montgomery pair correlation function."""
    # Accept either eigenvalues or pre-computed spacings
    if len(eigenvalues_or_spacings) > 0 and eigenvalues_or_spacings.max() > 10:
        spacings = normalized_spacings(eigenvalues_or_spacings)
    else:
        spacings = eigenvalues_or_spacings
    bins, hist = montgomery_pair_correlation(spacings)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(bins, hist, width=bins[1] - bins[0] if len(bins) > 1 else 0.1,
           alpha=0.6, color="steelblue", edgecolor="k", linewidth=0.4,
           label="Measured")

    s_th = np.linspace(0.01, bins.max(), 200)
    ax.plot(s_th, pair_correlation_theory(s_th), "r-", lw=2,
            label=r"Montgomery $R_2(s)=1-\mathrm{sinc}^2(s)$")

    ax.set_xlabel("Normalized spacing $s$", fontsize=12)
    ax.set_ylabel("Pair correlation", fontsize=12)
    ax.set_title("Montgomery pair correlation function", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_topology_comparison(results: dict,
                             save_path: str = "figures/fig4_topology.png"
                             ) -> None:
    """Fig 4: Triangle vs linear vs star vs random topology comparison."""
    topologies = list(results.keys())
    fidelities = [results[t].get("fidelity", 0) for t in topologies]
    correlations = [results[t].get("r_CR", 0) for t in topologies]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    colors = ["#2ecc71", "#e74c3c", "#f39c12", "#95a5a6"]
    ax1.bar(topologies, fidelities, color=colors[:len(topologies)],
            edgecolor="k", linewidth=0.5)
    ax1.set_ylabel("Fidelity (%)", fontsize=12)
    ax1.set_title("Circuit fidelity by topology", fontsize=13)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(topologies, correlations, color=colors[:len(topologies)],
            edgecolor="k", linewidth=0.5)
    ax2.set_ylabel(r"$r_{CR}$", fontsize=12)
    ax2.set_title("Correlation by topology", fontsize=13)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_tripartite_info(I3_values: list[float],
                         save_path: str = "figures/fig5_I3.png") -> None:
    """Fig 5: Tripartite mutual information across configurations."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(I3_values, "o-", color="steelblue", markersize=4, lw=1)
    ax.axhline(np.log2(12), color="r", ls="--", lw=1.5,
               label=f"Theory: log$_2$(12) = {np.log2(12):.3f} bits")
    ax.axhline(np.mean(I3_values), color="orange", ls=":", lw=1.5,
               label=f"Mean measured: {np.mean(I3_values):.3f} bits")
    ax.set_xlabel("Configuration index", fontsize=12)
    ax.set_ylabel("$I_3(C; Z; G)$  [bits]", fontsize=12)
    ax.set_title("Tripartite mutual information", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path}")
