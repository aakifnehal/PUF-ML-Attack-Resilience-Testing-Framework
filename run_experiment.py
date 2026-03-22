#!/usr/bin/env python3
"""Main entry point for PUF ML attack resilience experiments."""

import argparse
import os
import yaml
import numpy as np

from src.data_generation import generate_dataset, dataset_to_dataframe, load_dataset
from src.ml_attacks import run_all_attacks
from src.evaluation import (
    results_table, print_table,
    plot_accuracy_heatmap, plot_accuracy_bars, plot_response_bias,
)


def main():
    parser = argparse.ArgumentParser(
        description="PUF ML Attack Resilience Testing Framework"
    )
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--dataset", default=None, help="Path to existing CRP CSV")
    parser.add_argument("--generate-only", action="store_true",
                        help="Only generate dataset, skip ML attacks")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    out_dir = config.get("output", {}).get("dir", "results")
    os.makedirs(out_dir, exist_ok=True)
    fmt = config.get("output", {}).get("plot_format", "png")

    all_results = []

    if args.dataset:
        # Run attacks on an existing dataset
        print(f"Loading dataset from {args.dataset}")
        challenges, responses = load_dataset(args.dataset)
        print(f"  Loaded {len(responses)} CRPs, {challenges.shape[1]} bits")
        results = run_all_attacks(challenges, responses, config)
        for r in results:
            r["dataset_size"] = len(responses)
            r["instance"] = 0
        all_results.extend(results)
    else:
        # Generate and attack for each configured dataset size
        sizes = config["dataset"]["sizes"]
        n_instances = config["puf"]["n_instances"]

        for n_crps in sizes:
            print(f"\n{'='*50}")
            print(f"Dataset size: {n_crps:,} CRPs")
            print(f"{'='*50}")

            for inst in range(n_instances):
                seed = config.get("seed", 42) + inst
                challenges, responses, puf = generate_dataset(config, n_crps, seed=seed)

                bias = np.mean(responses)
                print(f"  Instance {inst}: bias={bias:.3f}")

                if args.generate_only:
                    continue

                results = run_all_attacks(challenges, responses, config)
                for r in results:
                    r["dataset_size"] = n_crps
                    r["instance"] = inst
                    print(f"    {r['model_name'].upper():>10}: {r['accuracy']*100:.2f}%")
                all_results.extend(results)

            # Save last instance dataset
            if config.get("output", {}).get("save_dataset", False):
                df = dataset_to_dataframe(challenges, responses)
                path = os.path.join(out_dir, f"crp_{n_crps}.csv")
                df.to_csv(path, index=False)
                print(f"  Saved: {path}")

        # Plot response bias for last generated dataset
        plot_response_bias(responses, out_dir, fmt)

    if args.generate_only:
        print("\nDataset generation complete (--generate-only).")
        return

    # Summary
    summary = results_table(all_results)
    print_table(summary)
    summary.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)

    # Plots
    if config.get("output", {}).get("save_plots", True):
        plot_accuracy_heatmap(summary, out_dir, fmt)
        plot_accuracy_bars(summary, out_dir, fmt)

    print(f"\nAll outputs saved to {out_dir}/")


if __name__ == "__main__":
    main()
