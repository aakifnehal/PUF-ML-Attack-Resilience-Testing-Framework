"""Utility functions: LFSR, feature transforms, I/O."""

import numpy as np


def lfsr_sequence(n_bits, taps, seed, n_challenges):
    """Generate pseudo-random challenges using a Galois LFSR.

    Args:
        n_bits: Register width (challenge length).
        taps: List of tap positions (1-indexed) for feedback polynomial.
        seed: Initial register state (nonzero integer).
        n_challenges: Number of challenge vectors to generate.

    Returns:
        ndarray of shape (n_challenges, n_bits) with binary {0,1} values.
    """
    state = seed & ((1 << n_bits) - 1)
    if state == 0:
        state = 1
    challenges = np.empty((n_challenges, n_bits), dtype=np.int8)
    for i in range(n_challenges):
        challenges[i] = [(state >> b) & 1 for b in range(n_bits)]
        # Galois LFSR step
        lsb = state & 1
        state >>= 1
        if lsb:
            for t in taps:
                state ^= 1 << (t - 1)
    return challenges


def random_challenges(n_bits, n_challenges, rng):
    """Generate uniformly random binary challenges."""
    return rng.integers(0, 2, size=(n_challenges, n_bits), dtype=np.int8)


def challenge_to_feature(challenges):
    """Transform {0,1} challenges to feature vectors Φ for the delay model.

    Φ_i = ∏_{j=i}^{n} (1 - 2·c_j),  Φ_{n+1} = 1

    Args:
        challenges: ndarray of shape (N, n) with values in {0,1}.

    Returns:
        ndarray of shape (N, n+1) with values in {-1, 1}.
    """
    transformed = 1 - 2 * challenges.astype(np.float64)  # map 0->1, 1->-1
    # Cumulative product from right to left
    features = np.cumprod(transformed[:, ::-1], axis=1)[:, ::-1]
    ones = np.ones((challenges.shape[0], 1), dtype=np.float64)
    return np.hstack([features, ones])
