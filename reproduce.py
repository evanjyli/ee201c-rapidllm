#!/usr/bin/env python
"""One-shot reproduction of the MTP case studies (MiMo-7B, A100 80GB, 1 GPU).

Grid: batch {32, 64} x output length {128, 256} x acceptance p {0.8, 0.6},
prompt 2048, MTP depth D = 3.

For every (batch, output) pair it runs one baseline (MTP off) and one MTP run per p.
Outputs go to results/ (CSV, Markdown table, plots, raw logs, per-run output dirs).

Usage (from the repo root, inside the venv):  python reproduce.py
"""
import copy
import csv
import os
import re
import shutil
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
HW = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL = "configs/model-config/course_project/mimo_7b_inf.yaml"

PROMPT = 2048
BATCHES = [32, 64]
OUTPUTS = [128, 256]
DEPTH = 3
PROBS = [0.8, 0.6]

RES = os.path.join(ROOT, "results")
for sub in ("configs", "logs", "runs"):
    os.makedirs(os.path.join(RES, sub), exist_ok=True)

base_cfg = yaml.safe_load(open(os.path.join(ROOT, MODEL)))


def num(pattern, text):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else float("nan")


def run(tag, batch, out_len, mtp):
    cfg = copy.deepcopy(base_cfg)
    mp = cfg["model_param"]
    mp["global_batch_size"] = batch
    mp["decode_len"] = out_len
    mp["seq_len"] = PROMPT + out_len  # seq_len = prefill + decode tokens
    cfg["project_param"] = {"mtp": mtp}
    cfg_path = os.path.join(RES, "configs", tag + ".yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    proc = subprocess.run(
        [sys.executable, "run_perf.py", "--hardware_config", HW, "--model_config", cfg_path],
        cwd=ROOT, capture_output=True, text=True,
    )
    log = proc.stdout + proc.stderr
    with open(os.path.join(RES, "logs", tag + ".log"), "w") as f:
        f.write(log)

    out_dir = os.path.join(ROOT, "output", "LLM")
    run_dir = os.path.join(RES, "runs", tag)
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    if os.path.isdir(out_dir):
        shutil.copytree(out_dir, run_dir)
    if proc.returncode != 0:
        print(f"[FAILED] {tag} (see results/logs/{tag}.log)")

    mem = ""
    mem_path = os.path.join(run_dir, "memory-summary", "memory_capacity_comparison.txt")
    if os.path.exists(mem_path):
        mem = open(mem_path).read()
    res = ""
    res_path = os.path.join(run_dir, "LLM_inference_results.txt")
    if os.path.exists(res_path):
        res = open(res_path).read()

    d = {
        "decode_s": num(r"\[decode\] time: ([\d.]+)s", log),
        "prefill_s": num(r"\[prefill\] time: ([\d.]+)s", log),
        "ttft_s": num(r"Time to First Token: ([\d.]+)s", res),
        "peak_gib": num(r"Max peak memory usage \(per gpu\): ([\d.]+)", mem),
        "over_capacity": "[WARN]" in mem,
    }
    m = re.search(r"\[MTP\].*?E\[tokens/round\]=([\d.]+), time/token=([\d.]+) ms "
                  r"\(baseline ([\d.]+) ms\), speedup=([\d.]+)x", log)
    if m:
        d["E"], d["mtp_ms_per_tok"], d["same_run_baseline_ms"], d["speedup"] = map(float, m.groups())
    return d


rows = []
for batch in BATCHES:
    for out_len in OUTPUTS:
        print(f"== batch={batch} output={out_len} ==")
        b = run(f"b{batch}_o{out_len}_baseline", batch, out_len, {"enabled": False})
        base_ms = b["decode_s"] / out_len * 1e3
        rows.append(dict(batch=batch, prompt=PROMPT, output=out_len, mode="baseline", D=0, p="",
                         E=1.0, ms_per_token=base_ms, speedup=1.0,
                         agg_tok_per_s=batch / (base_ms / 1e3), decode_s=b["decode_s"],
                         ttft_s=b["ttft_s"], peak_gib=b["peak_gib"], over_capacity=b["over_capacity"]))
        for p in PROBS:
            r = run(f"b{batch}_o{out_len}_D{DEPTH}_p{p}", batch, out_len,
                    {"enabled": True, "depth": DEPTH, "accept_prob": p})
            ms = r.get("mtp_ms_per_tok", float("nan"))
            rows.append(dict(batch=batch, prompt=PROMPT, output=out_len, mode="MTP", D=DEPTH, p=p,
                             E=r.get("E", float("nan")), ms_per_token=ms,
                             speedup=base_ms / ms if ms == ms else float("nan"),
                             agg_tok_per_s=batch / (ms / 1e3) if ms == ms else float("nan"),
                             decode_s=r["decode_s"], ttft_s=r["ttft_s"],
                             peak_gib=r["peak_gib"], over_capacity=r["over_capacity"]))

cols = list(rows[0].keys())
with open(os.path.join(RES, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(RES, "results.md"), "w") as f:
    f.write("| batch | output | mode | p | E | ms/token | speedup | agg tok/s | decode s | TTFT s | peak GiB |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['batch']} | {r['output']} | {r['mode']} | {r['p']} | {r['E']:.3f} | "
                f"{r['ms_per_token']:.3f} | {r['speedup']:.3f}x | {r['agg_tok_per_s']:.1f} | "
                f"{r['decode_s']:.3f} | {r['ttft_s']:.3f} | {r['peak_gib']:.2f}"
                f"{' (OVER CAPACITY)' if r['over_capacity'] else ''} |\n")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mtp = [r for r in rows if r["mode"] == "MTP"]
    labels = [f"B{r['batch']}/O{r['output']}\np={r['p']}" for r in mtp]
    for key, ylabel, fname in (("speedup", "Speedup over normal decode (x)", "speedup.png"),
                               ("peak_gib", "Peak memory per GPU (GiB)", "peak_memory.png")):
        plt.figure(figsize=(9, 4))
        plt.bar(labels, [r[key] for r in mtp], color="#E8A33D")
        if key == "speedup":
            plt.axhline(1.0, color="gray", ls="--")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(os.path.join(RES, fname), dpi=150)
        plt.close()
except ImportError:
    print("matplotlib not installed; skipping plots (CSV and Markdown tables were still written).")

print("\nDone. See results/results.md, results/results.csv and results/*.png")