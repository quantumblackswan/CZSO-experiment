# Copyright 2025-2026 Kevin Henry Miller / Q-Bond Network DeSci DAO, LLC
# SPDX-License-Identifier: Apache-2.0

"""
Physical and mathematical constants for the CZSO experiment.

All values are either derived analytically or taken from standard references
(LMFDB, Odlyzko tables). No fitted parameters.
"""

from __future__ import annotations
import math

# Universal information-curvature constant
LAMBDA_Q: float = 1.0 - 6.0 / (math.pi ** 2)  # 0.341635449...

# First 100 nontrivial Riemann zeta zeros (imaginary parts, positive)
# Source: Andrew Odlyzko tables / LMFDB
RIEMANN_ZEROS: tuple[float, ...] = (
    14.134725,  21.022040,  25.010858,  30.424876,  32.935062,
    37.586178,  40.918719,  43.327073,  48.005151,  49.773832,
    52.970321,  56.446248,  59.347044,  60.831779,  65.112544,
    67.079811,  69.546402,  72.067158,  75.704691,  77.144840,
    79.337375,  82.910381,  84.735493,  87.425275,  88.809111,
    92.491899,  94.651344,  95.870634,  98.831194, 101.317851,
   103.725538, 105.446623, 107.168611, 111.029536, 111.874659,
   114.320220, 116.226680, 118.790783, 121.370125, 122.946829,
   124.256819, 127.516684, 129.578704, 131.087688, 133.497737,
   134.756510, 138.116042, 139.736209, 141.123707, 143.111846,
   146.000982, 147.422765, 150.053520, 150.925258, 153.024694,
   156.112909, 157.597592, 158.849988, 161.188964, 163.030709,
   165.537069, 167.184439, 169.094515, 169.911977, 173.411537,
   174.754191, 176.441434, 178.377407, 179.916484, 182.207078,
   184.874467, 185.598783, 187.228922, 189.416158, 192.026656,
   193.079726, 195.265396, 196.876481, 198.015310, 201.264751,
   202.493595, 204.189671, 205.394697, 207.906259, 209.576509,
   211.690862, 213.347919, 214.547044, 216.169538, 219.067596,
   220.714919, 221.430705, 224.007000, 224.983324, 227.421444,
   229.337413, 231.250189, 231.987235, 233.693404, 236.524230,
)

# First 50 primes (for prime-gap register encoding)
PRIMES_50: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
    127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
    179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
)

# Alias for backward compatibility
PRIMES = PRIMES_50

# Prime gaps (p_{k+1} - p_k)
PRIME_GAPS: tuple[int, ...] = tuple(
    PRIMES_50[i + 1] - PRIMES_50[i] for i in range(len(PRIMES_50) - 1)
)

# Representative Collatz starting integers (diverse stopping times)
REPRESENTATIVE_N: tuple[int, ...] = (
    7, 9, 15, 19, 25, 27, 31, 41, 47, 55,
    63, 73, 87, 91, 97, 111, 127, 159, 175, 191,
    223, 255, 283, 313, 327, 341, 381, 415, 447, 479,
    511, 553, 585, 639, 671, 703, 735, 767, 799, 831,
    863, 895, 927, 959, 991, 997, 999, 511, 871, 937,
)

# Experiment defaults
N_SHOTS: int = 8_192
DEFAULT_SHOTS: int = N_SHOTS  # alias
N_QUBITS: int = 9            # 3 registers x 3 qubits
NUM_QUBITS: int = N_QUBITS   # alias
NUM_LAYERS: int = 12
NUM_GATES: int = 47           # counted in the triangle circuit
SEED: int = 42
