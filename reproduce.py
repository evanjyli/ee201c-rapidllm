#!/usr/bin/env python3
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml


HARDWARE_CONFIG = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
EXPERIMENT_CONFIGS = [
    "mimo_baseline.yaml",
    "mimo_fixed_p060.yaml",
    "mimo_fixed_p080.yaml",
    "mimo_fixed_high_profile.yaml",
    "mimo_dynamic_high_profile.yaml",
    "mimo_dynamic_high_profile_t10.yaml",
    "mimo_fixed_medium_profile.yaml",
    "mimo_dynamic_medium_profile_t3.yaml",
    "mimo_dynamic_medium_profile_t10.yaml",
    "mimo_fixed_declining_profile.yaml",
    "mimo_dynamic_declining_profile.yaml",
    "mimo_dynamic_declining_profile_t10.yaml",
]


def run_step(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def parse_last_float(text: str, pattern: str):
    matches = re.findall(pattern, text)
    return float(matches[-1]) if matches else None


def expected_tokens_from_profile(depth: int, profile: list[float]) -> float:
    padded = [min(1.0, max(0.0, float(p))) for p in profile]
    if len(padded) < depth:
        padded.extend([0.0] * (depth - len(padded)))
    cumulative = 1.0
    expected = 1.0
    for prob in padded[:depth]:
        cumulative *= prob
        expected += cumulative
    return float(expected)


def run_experiment_grid(repo: Path) -> Path:
    hardware = repo / HARDWARE_CONFIG
    config_dir = repo / "configs" / "model-config" / "course_project" / "mtp_experiment"
    results_dir = repo / "output" / "mtp_experiment_grid"
    results_dir.mkdir(parents=True, exist_ok=True)

    result_txt = repo / "output" / "LLM" / "LLM_inference_results.txt"
    memory_txt = repo / "output" / "LLM" / "memory-summary" / "memory_capacity_comparison.txt"

    rows = []
    total_configs = len(EXPERIMENT_CONFIGS)
    for idx, config_name in enumerate(EXPERIMENT_CONFIGS, start=1):
        stem = Path(config_name).stem
        config_path = config_dir / config_name
        log_path = results_dir / f"{stem}.log"
        print(f"[{idx}/{total_configs}] Running {stem} ...", flush=True)

        proc = subprocess.run(
            [
                sys.executable,
                "run_perf.py",
                "--hardware_config",
                str(hardware),
                "--model_config",
                str(config_path),
            ],
            cwd=repo,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log_path.write_text(proc.stdout)

        cfg = yaml.safe_load(config_path.read_text())
        batch = int(cfg["model_param"]["global_batch_size"])
        project_param = cfg.get("project_param") or {}

        inf_text = result_txt.read_text() if result_txt.exists() else ""
        mem_text = memory_txt.read_text() if memory_txt.exists() else ""

        decode_time = parse_last_float(inf_text, r"Decode Time:\s*([0-9.]+)s")
        total_time = parse_last_float(inf_text, r"Inference Time for batch:\s*([0-9.]+)s")
        peak_memory = parse_last_float(
            mem_text,
            r"(?:Max peak memory usage \(per gpu\)|Simulated peak memory usage):\s*([0-9.]+) GiB",
        )
        throughput = (batch / decode_time) if decode_time else None

        selected_match = re.findall(r"selected_depth=([0-9]+)", proc.stdout)
        marginal_match = re.findall(r"marginal_improvement=([-0-9.]+)", proc.stdout)
        accepted_match = re.findall(r"accepted_tokens_per_round=([0-9.]+)", proc.stdout)

        selected_depth = float(selected_match[-1]) if selected_match else ""
        marginal_improvement = float(marginal_match[-1]) if marginal_match else ""
        accepted_tokens = float(accepted_match[-1]) if accepted_match else ""

        profile = project_param.get("mtp_acceptance_probs")
        threshold = project_param.get("mtp_improvement_threshold", "")
        if profile is not None:
            profile_str = ",".join(str(float(p)) for p in profile)
            if not stem.startswith("mimo_dynamic_"):
                depth = int(project_param.get("mtp_depth", len(profile)))
                selected_depth = float(depth)
                accepted_tokens = expected_tokens_from_profile(depth, profile)
        else:
            profile_str = ""
            if stem != "mimo_baseline" and project_param:
                selected_depth = float(project_param.get("mtp_depth", 0))

        rows.append(
            {
                "config": stem,
                "batch": batch,
                "decode_time_s": decode_time,
                "total_time_s": total_time,
                "peak_memory_gib": peak_memory,
                "decode_throughput_tok_s": round(throughput, 4) if throughput is not None else "",
                "memory_delta_gib": "",
                "selected_depth": selected_depth,
                "marginal_improvement": marginal_improvement,
                "accepted_tokens_per_round": accepted_tokens,
                "acceptance_profile": profile_str,
                "improvement_threshold": threshold if stem.startswith("mimo_dynamic_") else "",
                "speedup_vs_baseline": "",
            }
        )

    baseline_row = next(r for r in rows if r["config"] == "mimo_baseline")
    baseline_decode = float(baseline_row["decode_time_s"])
    baseline_memory = float(baseline_row["peak_memory_gib"])
    for row in rows:
        row["speedup_vs_baseline"] = baseline_decode / float(row["decode_time_s"])
        if row["peak_memory_gib"] is not None and not math.isnan(float(row["peak_memory_gib"])):
            row["memory_delta_gib"] = float(row["peak_memory_gib"]) - baseline_memory

    csv_path = results_dir / "results.csv"
    columns = [
        "config",
        "batch",
        "decode_time_s",
        "total_time_s",
        "peak_memory_gib",
        "decode_throughput_tok_s",
        "memory_delta_gib",
        "selected_depth",
        "marginal_improvement",
        "accepted_tokens_per_round",
        "acceptance_profile",
        "improvement_threshold",
        "speedup_vs_baseline",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nExperiment grid results written to {csv_path}", flush=True)
    return csv_path


def main() -> None:
    repo = Path(__file__).resolve().parent

    # 1. Original Course Project 4 sweep + plots
    run_step([sys.executable, "project4_eval.py"], cwd=repo)
    run_step(
        [
            sys.executable,
            "plot_project4_results.py",
            "--csv",
            "output/project4_results.csv",
            "--output-dir",
            "output/project4_graphs",
        ],
        cwd=repo,
    )

    # 2. Dynamic vs. fixed MTP depth case study + plots
    exp_csv = run_experiment_grid(repo)
    run_step(
        [
            sys.executable,
            "plot_project4_results.py",
            "--csv",
            str(exp_csv.relative_to(repo)),
            "--output-dir",
            "output/mtp_experiment_grid/graphs",
        ],
        cwd=repo,
    )

    print("\nAll presentation results regenerated successfully:")
    for path in (
        "output/project4_results.csv",
        "output/project4_summary.txt",
        "output/project4_graphs/project4_summary.png",
        "output/project4_graphs/project4_speedup.png",
        "output/mtp_experiment_grid/results.csv",
        "output/mtp_experiment_grid/graphs/mtp_experiment_summary.png",
        "output/mtp_experiment_grid/graphs/mtp_experiment_speedup.png",
    ):
        print(f"  - {repo / path}")


if __name__ == "__main__":
    main()
