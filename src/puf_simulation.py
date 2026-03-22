"""Arbiter PUF simulation using the additive delay model."""

import numpy as np
from .utils import challenge_to_feature


class ArbiterPUF:
    """Single Arbiter PUF instance using the additive delay model.

    The PUF is characterized by a weight vector w of length (n+1).
    Response: r = sign(w^T · Φ(c))
    """

    def __init__(self, n_bits, seed=None, noisiness=0.0, weight_sigma=1.0):
        self.n_bits = n_bits
        self.noisiness = noisiness
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, weight_sigma, size=n_bits + 1)
        self._rng = rng

    def evaluate(self, challenges):
        """Evaluate PUF on binary challenges.

        Args:
            challenges: ndarray (N, n_bits) with {0,1} values.

        Returns:
            ndarray (N,) with {0,1} responses.
        """
        features = challenge_to_feature(challenges)
        delay_diff = features @ self.weights
        if self.noisiness > 0:
            noise = self._rng.normal(0, self.noisiness, size=delay_diff.shape)
            delay_diff += noise
        return (delay_diff >= 0).astype(np.int8)


class RecomposedPUF:
    """OAX-PUF: OR-AND-XOR recomposition of multiple Arbiter PUFs.

    Final response = XOR(OR_module, AND_module, XOR_module)
    """

    def __init__(self, n_bits, or_count, and_count, xor_count,
                 seed=None, noisiness=0.0, weight_sigma=1.0):
        self.n_bits = n_bits
        self.or_count = or_count
        self.and_count = and_count
        self.xor_count = xor_count

        rng = np.random.default_rng(seed)
        total = or_count + and_count + xor_count
        seeds = rng.integers(0, 2**31, size=total)

        idx = 0
        self.or_pufs = [ArbiterPUF(n_bits, int(seeds[idx + i]), noisiness, weight_sigma)
                        for i in range(or_count)]
        idx += or_count
        self.and_pufs = [ArbiterPUF(n_bits, int(seeds[idx + i]), noisiness, weight_sigma)
                         for i in range(and_count)]
        idx += and_count
        self.xor_pufs = [ArbiterPUF(n_bits, int(seeds[idx + i]), noisiness, weight_sigma)
                         for i in range(xor_count)]

    def evaluate(self, challenges):
        """Evaluate recomposed PUF on challenges.

        Returns:
            ndarray (N,) with {0,1} responses.
        """
        n = challenges.shape[0]
        result = np.zeros(n, dtype=np.int8)

        # OR module: any PUF outputs 1 → 1
        if self.or_pufs:
            or_resp = np.stack([p.evaluate(challenges) for p in self.or_pufs])
            r_or = np.any(or_resp, axis=0).astype(np.int8)
            result ^= r_or

        # AND module: all PUFs output 1 → 1
        if self.and_pufs:
            and_resp = np.stack([p.evaluate(challenges) for p in self.and_pufs])
            r_and = np.all(and_resp, axis=0).astype(np.int8)
            result ^= r_and

        # XOR module: parity of all PUF outputs
        if self.xor_pufs:
            xor_resp = np.stack([p.evaluate(challenges) for p in self.xor_pufs])
            r_xor = np.bitwise_xor.reduce(xor_resp, axis=0)
            result ^= r_xor

        return result
