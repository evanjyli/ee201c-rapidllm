#!/usr/bin/env python3
"""Run the Project 4 MiMo baseline/MTP sweep and write CSV plus text summaries."""

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


# E[tokens/round] = sum(p**i for i=0..D).
def expected_tokens(depth, acceptance_prob):
    if isinstance(acceptance_prob, (list, tuple)):
        profile = [min(1.0, max(0.0, float(p))) for p in acceptance_prob][:depth]
        cumulative = 1.0
        expected = 1.0
        for probability in profile:
            cumulative *= probability
            expected += cumulative
        return float(expected)

    p = min(1.0, max(0.0, float(acceptance_prob)))
    return float(depth + 1 if p >= 1.0 else sum(p ** i for i in range(depth + 1)))


def parse_float(text, pattern):
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


# create each temporary baseline or MTP model configuration.
def run_case(repo, hardware, base_model, batch, prompt, output, mtp_depth, p,
             acceptance_profile=None, dynamic_depth=False, improvement_threshold=0.03):
    data = yaml.safe_load(base_model.read_text())
    data["model_param"]["global_batch_size"] = batch
    data["model_param"]["seq_len"] = prompt + output
    data["model_param"]["decode_len"] = output

    if mtp_depth is None:
        data.pop("project_param", None)
        label = "baseline"
    else:
        data["project_param"] = {
            "mtp_depth": mtp_depth,
            "mtp_acceptance_prob": p,
        }
        if acceptance_profile is not None:
            data["project_param"]["mtp_acceptance_probs"] = acceptance_profile
        if dynamic_depth:
            data["project_param"]["mtp_dynamic_depth"] = True
            data["project_param"]["mtp_improvement_threshold"] = improvement_threshold
        label = f"mtp_dynamic_d{mtp_depth}_t{improvement_threshold:g}" if dynamic_depth else f"mtp_d{mtp_depth}_p{p:g}"

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
        model_path = handle.name

    try:
        subprocess.run(
            [sys.executable, "run_perf.py", "--hardware_config", str(hardware), "--model_config", model_path],
            cwd=repo,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        result_path = repo / "output" / "LLM" / "LLM_inference_results.txt"
        text = result_path.read_text() if result_path.exists() else ""
        memory_path = repo / "output" / "LLM" / "memory-summary" / "memory_capacity_comparison.txt"
        memory_text = memory_path.read_text() if memory_path.exists() else ""

        decode_time = parse_float(text, r"Decode Time:\s*([0-9.]+)s")
        total_time = parse_float(text, r"Inference Time for batch:\s*([0-9.]+)s")
        peak_memory = parse_float(memory_text, r"Max peak memory usage \(per gpu\):\s*([0-9.]+) GiB")
        return {
            "label": label,
            "batch": batch,
            "prompt": prompt,
            "output": output,
            "mtp_depth": 0 if mtp_depth is None else mtp_depth,
            "p": "-" if p is None else p,
            "decode_time_s": decode_time,
            "total_time_s": total_time,
            "decode_time_per_output_token_s": (decode_time / output) if decode_time is not None else None,
            "peak_memory_gib": peak_memory,
        }
    finally:
        os.unlink(model_path)


def main():
    parser = argparse.ArgumentParser(description="Sweep Project 4 MiMo baseline vs MTP")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--hardware", default="configs/hardware-config/course_project/a100_80GB_1gpu.yaml")
    parser.add_argument("--model", default="configs/model-config/course_project/mimo_7b_inf.yaml")
    parser.add_argument("--output", default="output/project4_results.csv")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    hardware = (repo / args.hardware).resolve()
    model = (repo / args.model).resolve()

    # evaluate every batch/output combination against both acceptance probabilities
    rows = []
    for batch in (32, 64):
        for output in (128, 256):
            baseline = run_case(repo, hardware, model, batch, 2048, output, None, None)
            rows.append(baseline)
            for p in (0.8, 0.6):
                mtp = run_case(repo, hardware, model, batch, 2048, output, 3, p)
                mtp["speedup_vs_baseline"] = (
                    baseline["decode_time_s"] / mtp["decode_time_s"]
                    if baseline["decode_time_s"] and mtp["decode_time_s"] else None
                )
                mtp["expected_tokens_per_round"] = expected_tokens(3, p)
                mtp["speculative_rounds"] = math.ceil(output / mtp["expected_tokens_per_round"])
                mtp["memory_delta_gib"] = (
                    mtp["peak_memory_gib"] - baseline["peak_memory_gib"]
                    if mtp["peak_memory_gib"] is not None and baseline["peak_memory_gib"] is not None else None
                )
                rows.append(mtp)

    out = repo / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "label", "batch", "prompt", "output", "mtp_depth", "p", "decode_time_s",
        "total_time_s", "decode_time_per_output_token_s", "peak_memory_gib",
        "speedup_vs_baseline", "expected_tokens_per_round", "speculative_rounds", "memory_delta_gib",
    ]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summary_path = repo / "output" / "project4_summary.txt"
    with summary_path.open("w") as handle:
        handle.write("Project 4: MTP speculative decoding\n")
        handle.write("Model: MiMo-7B; D=3; prompt=2048\n")
        handle.write("Baseline: no project_param MTP block\n")
        handle.write("p=0.8 and p=0.6 evaluated against batches 32/64 and output lengths 128/256\n")
        handle.write("Metrics: decode time, time per output token, speedup, and peak-memory delta\n")

    print(f"Project 4 results written to {out}")
    print(f"Project 4 summary written to {summary_path}")


if __name__ == "__main__":
    main()
