"""Evaluation: metrics, tables, and plots."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate


def results_table(all_results):
    """Build a summary DataFrame from experiment results.

    Args:
        all_results: List of dicts with keys
            'dataset_size', 'instance', 'model_name', 'accuracy'.

    Returns:
        DataFrame with columns [Dataset Size, Model, Accuracy (%)].
    """
    rows = []
    for r in all_results:
        rows.append({
            "Dataset Size": r["dataset_size"],
            "Instance": r.get("instance", 0),
            "Model": r["model_name"].upper(),
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
        })
    df = pd.DataFrame(rows)
    # Average over instances
    summary = (
        df.groupby(["Dataset Size", "Model"])["Accuracy (%)"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["Dataset Size", "Model", "Mean Acc (%)", "Std (%)"]
    summary["Std (%)"] = summary["Std (%)"].fillna(0).round(2)
    summary["Mean Acc (%)"] = summary["Mean Acc (%)"].round(2)
    return summary


def print_table(summary_df):
    """Pretty-print the results table."""
    print("\n" + "=" * 60)
    print("ML ATTACK RESULTS")
    print("=" * 60)
    print(tabulate(summary_df, headers="keys", tablefmt="github", showindex=False))
    print("=" * 60 + "\n")


def plot_accuracy_heatmap(summary_df, output_dir, fmt="png"):
    """Generate a heatmap of model accuracy vs dataset size."""
    pivot = summary_df.pivot(index="Model", columns="Dataset Size", values="Mean Acc (%)")
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn_r",
                vmin=45, vmax=100, linewidths=0.5)
    plt.title("ML Attack Prediction Accuracy (%)\n(Lower = More Secure)")
    plt.tight_layout()
    path = os.path.join(output_dir, f"accuracy_heatmap.{fmt}")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_accuracy_bars(summary_df, output_dir, fmt="png"):
    """Bar chart of accuracy per model, grouped by dataset size."""
    plt.figure(figsize=(12, 6))
    sizes = sorted(summary_df["Dataset Size"].unique())
    models = sorted(summary_df["Model"].unique())
    x = np.arange(len(models))
    width = 0.8 / len(sizes)

    for i, sz in enumerate(sizes):
        subset = summary_df[summary_df["Dataset Size"] == sz].set_index("Model")
        vals = [subset.loc[m, "Mean Acc (%)"] if m in subset.index else 0 for m in models]
        plt.bar(x + i * width, vals, width, label=f"{sz:,} CRPs")

    plt.axhline(y=50, color="red", linestyle="--", alpha=0.7, label="Random (50%)")
    plt.xticks(x + width * len(sizes) / 2, models)
    plt.ylabel("Prediction Accuracy (%)")
    plt.title("ML Attack Accuracy by Model and Dataset Size")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, f"accuracy_bars.{fmt}")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_response_bias(responses, output_dir, fmt="png"):
    """Plot response bit distribution to check for bias."""
    ones = np.mean(responses)
    plt.figure(figsize=(6, 4))
    plt.bar(["0", "1"], [1 - ones, ones], color=["#3498db", "#e74c3c"])
    plt.ylabel("Proportion")
    plt.title(f"Response Bit Distribution (bias = {ones:.3f})")
    plt.ylim(0, 1)
    plt.tight_layout()
    path = os.path.join(output_dir, f"response_bias.{fmt}")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
