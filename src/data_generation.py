"""CRP dataset generation for ML attack evaluation."""

import numpy as np
import pandas as pd
from .utils import lfsr_sequence, random_challenges
from .puf_simulation import ArbiterPUF, RecomposedPUF


def generate_dataset(config, n_crps, puf_instance=None, seed=None):
    """Generate a CRP dataset from config.

    Args:
        config: Parsed YAML config dict.
        n_crps: Number of challenge-response pairs.
        puf_instance: Optional pre-built PUF. If None, built from config.
        seed: Random seed override.

    Returns:
        (challenges, responses) — both ndarray.
    """
    cfg_puf = config["puf"]
    cfg_ds = config["dataset"]
    n_bits = cfg_puf["n_bits"]
    seed = seed or config.get("seed", 42)
    rng = np.random.default_rng(seed)

    # Generate challenges
    if cfg_ds["challenge_mode"] == "lfsr":
        challenges = lfsr_sequence(
            n_bits, cfg_ds["lfsr_taps"], cfg_ds["lfsr_seed"], n_crps
        )
    else:
        challenges = random_challenges(n_bits, n_crps, rng)

    # Build PUF if not provided
    if puf_instance is None:
        cfg_r = config["recomposition"]
        if cfg_r["or_count"] + cfg_r["and_count"] + cfg_r["xor_count"] > 0:
            puf_instance = RecomposedPUF(
                n_bits, cfg_r["or_count"], cfg_r["and_count"], cfg_r["xor_count"],
                seed=seed, noisiness=cfg_puf["noisiness"],
                weight_sigma=cfg_puf["weight_sigma"],
            )
        else:
            puf_instance = ArbiterPUF(
                n_bits, seed=seed, noisiness=cfg_puf["noisiness"],
                weight_sigma=cfg_puf["weight_sigma"],
            )

    responses = puf_instance.evaluate(challenges)
    return challenges, responses, puf_instance


def dataset_to_dataframe(challenges, responses):
    """Convert arrays to a pandas DataFrame for saving/inspection."""
    n_bits = challenges.shape[1]
    cols = {f"c{i}": challenges[:, i] for i in range(n_bits)}
    cols["response"] = responses
    return pd.DataFrame(cols)


def load_dataset(path):
    """Load a CRP dataset from CSV.

    Returns:
        (challenges ndarray, responses ndarray)
    """
    df = pd.read_csv(path)
    resp_col = [c for c in df.columns if c.startswith("response") or c == "r"]
    resp_col = resp_col[0] if resp_col else df.columns[-1]
    responses = df[resp_col].values.astype(np.int8)
    challenge_cols = [c for c in df.columns if c != resp_col]
    challenges = df[challenge_cols].values.astype(np.int8)
    return challenges, responses
