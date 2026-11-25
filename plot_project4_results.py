#!/usr/bin/env python3
"""Plot Project 4 fixed/dynamic MTP results from project or experiment CSVs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_results(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    results = pd.read_csv(csv_path)

    if "label" in results:
        kind = "project4"
    elif "config" in results:
        kind = "experiment"
    else:
        raise ValueError("CSV must contain 'label' or 'config'")

    results["kind"] = kind

    if kind == "project4":
        required = {
            "batch", "output", "decode_time_per_output_token_s",
            "speedup_vs_baseline", "peak_memory_gib", "memory_delta_gib", "label",
        }
        missing = required.difference(results.columns)
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        results["name"] = results["label"]
        results["decode_seconds"] = results["decode_time_s"]
        results["throughput"] = pd.to_numeric(results["decode_time_s"], errors="coerce")
    else:
        required = {
            "config", "batch", "decode_time_s", "total_time_s",
            "peak_memory_gib", "speedup_vs_baseline",
        }
        missing = required.difference(results.columns)
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        results["name"] = results["config"]
        results["decode_seconds"] = pd.to_numeric(results["decode_time_s"], errors="coerce")
        results["throughput"] = pd.to_numeric(results["decode_throughput_tok_s"], errors="coerce")

    for column in (
        "batch", "output", "mtp_depth", "p",
        "decode_time_per_output_token_s", "decode_seconds", "total_time_s",
        "peak_memory_gib", "memory_delta_gib", "selected_depth",
        "marginal_improvement", "accepted_tokens_per_round",
        "improvement_threshold", "speedup_vs_baseline",
    ):
        if column in results:
            results[column] = pd.to_numeric(results[column], errors="coerce")

    return results


def plot_experiment_results(results: pd.DataFrame, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    order = [
        "mimo_baseline",
        "mimo_fixed_p060",
        "mimo_fixed_p080",
        "mimo_fixed_high_profile",
        "mimo_dynamic_high_profile",
        "mimo_dynamic_high_profile_t10",
        "mimo_fixed_medium_profile",
        "mimo_dynamic_medium_profile_t3", "mimo_dynamic_medium_profile_t10",
        "mimo_fixed_declining_profile",
        "mimo_dynamic_declining_profile", "mimo_dynamic_declining_profile_t10",
    ]
    row_order = [name for name in order if name in set(results["name"])]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    names = row_order
    decode = results.set_index("name").loc[names, "decode_seconds"]
    axes[0, 0].bar(names, decode, color="tab:blue")
    axes[0, 0].set_title("Decode Time")
    axes[0, 0].set_ylabel("Seconds")
    axes[0, 0].tick_params(axis="x", rotation=55)
    axes[0, 0].grid(axis="y", alpha=0.25)

    speedup = results.set_index("name").loc[names, "speedup_vs_baseline"]
    axes[0, 1].bar(names, speedup, color="tab:orange")
    axes[0, 1].axhline(1.0, color="black", linestyle="--")
    axes[0, 1].set_title("Speedup vs Baseline")
    axes[0, 1].set_ylabel("Speedup (x)")
    axes[0, 1].tick_params(axis="x", rotation=55)
    axes[0, 1].grid(axis="y", alpha=0.25)

    memory = results.set_index("name").loc[names, "peak_memory_gib"]
    axes[1, 0].bar(names, memory, color="tab:green")
    axes[1, 0].set_title("Peak Memory")
    axes[1, 0].set_ylabel("GiB")
    axes[1, 0].tick_params(axis="x", rotation=55)
    axes[1, 0].grid(axis="y", alpha=0.25)

    dynamic = results[results["name"].str.startswith("mimo_dynamic_")].copy()
    dynamic["profile"] = dynamic["name"].str.extract(r"mimo_dynamic_(high|medium|declining)")[0]
    axes[1, 1].scatter(dynamic["selected_depth"], dynamic["marginal_improvement"], s=70)
    for _, row in dynamic.iterrows():
        axes[1, 1].annotate(row["name"].replace("mimo_dynamic_", ""),
                           (row["selected_depth"], row["marginal_improvement"]), fontsize=7)
    axes[1, 1].axhline(0.0, color="black", linestyle="--")
    axes[1, 1].set_title("Dynamic MTP: Selected Depth vs Marginal Improvement")
    axes[1, 1].set_xlabel("Selected depth")
    axes[1, 1].set_ylabel("Marginal improvement")
    axes[1, 1].grid(alpha=0.25)

    summary_path = output_dir / "mtp_experiment_summary.png"
    fig.savefig(summary_path, dpi=180)
    plt.close(fig)
    saved.append(summary_path)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.bar(names, speedup, color="tab:purple")
    ax.axhline(1.0, color="black", linestyle="--", label="Baseline")
    ax.set_title("MTP Experiment Speedup")
    ax.set_ylabel("Speedup vs baseline (x)")
    ax.tick_params(axis="x", rotation=55)
    ax.grid(axis="y", alpha=0.25)

    speedup_path = output_dir / "mtp_experiment_speedup.png"
    fig.savefig(speedup_path, dpi=180)
    plt.close(fig)
    saved.append(speedup_path)

    return saved


def _mtp_p_values(mtp: pd.DataFrame) -> list[float]:
    if "p" not in mtp or not mtp["p"].notna().any():
        return []
    return sorted(mtp["p"].dropna().unique(), reverse=True)


def plot_project4_results(results: pd.DataFrame, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = results[results["name"] == "baseline"]
    mtp = results[results["name"] != "baseline"]
    batches = sorted(results["batch"].dropna().unique())
    p_values = _mtp_p_values(mtp)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    for batch in batches:
        base = baseline[baseline["batch"] == batch].sort_values("output") if "output" in results else pd.DataFrame()
        if not base.empty:
            axes[0, 0].plot(base["output"], base["decode_time_per_output_token_s"] * 1000,
                            color="tab:gray", marker="o", label=f"Baseline batch {int(batch)}")
        for p in p_values:
            subset = mtp[(mtp["batch"] == batch) & (mtp["p"] == p)].sort_values("output")
            if not subset.empty:
                axes[0, 0].plot(subset["output"], subset["decode_time_per_output_token_s"] * 1000,
                                marker="o", label=f"MTP p={p:g}, batch {int(batch)}")

    axes[0, 0].set_title("Decode Time per Output Token")
    axes[0, 0].set_xlabel("Output length (tokens)")
    axes[0, 0].set_ylabel("Milliseconds / output token")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    for batch in batches:
        if p_values:
            for p in p_values:
                subset = mtp[(mtp["batch"] == batch) & (mtp["p"] == p)].sort_values("output")
                if not subset.empty:
                    axes[0, 1].plot(subset["output"], subset["speedup_vs_baseline"],
                                    marker="o", label=f"p={p:g}, batch {int(batch)}")
        else:
            subset = mtp[mtp["batch"] == batch].sort_values("output")
            if not subset.empty:
                axes[0, 1].plot(subset["output"], subset["speedup_vs_baseline"],
                                marker="o", label=f"Batch {int(batch)}")

    axes[0, 1].axhline(1.0, color="black", linestyle="--")
    axes[0, 1].set_title("MTP Speedup vs Baseline")
    axes[0, 1].set_xlabel("Output length (tokens)")
    axes[0, 1].set_ylabel("Speedup (x)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    for batch in batches:
        subset = results[results["batch"] == batch]
        axes[1, 0].plot(range(len(subset)), subset["peak_memory_gib"],
                        marker="o", label=f"Batch {int(batch)}")

    axes[1, 0].set_title("Peak Memory vs Baseline and MTP")
    axes[1, 0].set_xlabel("Sweep row")
    axes[1, 0].set_ylabel("Peak memory (GiB)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    for batch in sorted(mtp["batch"].dropna().unique()) if not mtp.empty else []:
        subset = mtp[mtp["batch"] == batch].groupby("output", as_index=False)["memory_delta_gib"].max()
        axes[1, 1].plot(subset["output"], subset["memory_delta_gib"],
                        marker="o", label=f"Batch {int(batch)}")

    axes[1, 1].set_title("MTP Peak-Memory Delta")
    axes[1, 1].set_xlabel("Output length (tokens)")
    axes[1, 1].set_ylabel("Memory increase vs baseline (GiB)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    summary_path = output_dir / "project4_summary.png"
    fig.savefig(summary_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for batch in sorted(mtp["batch"].dropna().unique()) if not mtp.empty else []:
        if p_values:
            for p in p_values:
                subset = mtp[(mtp["batch"] == batch) & (mtp["p"] == p)].sort_values("output")
                if not subset.empty:
                    ax.plot(subset["output"], subset["speedup_vs_baseline"],
                            marker="o", label=f"p={p:g}, batch {int(batch)}")
        else:
            subset = mtp[mtp["batch"] == batch].sort_values("output")
            if not subset.empty:
                ax.plot(subset["output"], subset["speedup_vs_baseline"],
                        marker="o", label=f"Batch {int(batch)}")
    ax.axhline(1.0, color="black", linestyle="--", label="Baseline")
    ax.set_title("Project 4: MTP Speedup")
    ax.set_xlabel("Output length (tokens)")
    ax.set_ylabel("Speedup vs baseline (x)")
    ax.legend()
    ax.grid(alpha=0.25)

    speedup_path = output_dir / "project4_speedup.png"
    fig.savefig(speedup_path, dpi=180)
    plt.close(fig)

    return [summary_path, speedup_path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="output/project4_results.csv")
    parser.add_argument("--output-dir", default="output/project4_graphs")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent
    csv_path = (repo / args.csv).resolve()
    output_dir = (repo / args.output_dir).resolve()
    results = load_results(csv_path)

    if results["kind"].iloc[0] == "experiment":
        saved = plot_experiment_results(results, output_dir)
    else:
        saved = plot_project4_results(results, output_dir)

    print("MTP graphs written:")
    for path in saved:
        print(f"  {path}")


if __name__ == "__main__":
    main()
