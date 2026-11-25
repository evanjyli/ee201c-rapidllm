# Speculative Decoding with Multi-Token Prediction

This repository implements and evaluates **Multi-Token Prediction (MTP) speculative decoding** (Course Project 4) plus an extended **dynamic MTP depth selection** case study on top of the RAPID-LLM analytical simulator (`course` branch).
---

## 1. Setup & Dependencies

### Prerequisites
- Python **3.12+** (tested on Python 3.13)
- Required Python packages from [`requirements.txt`](requirements.txt): `graphviz==0.21`, `numpy==2.3.3`, `pandas==2.3.1`, `pyyaml==6.0.2`, `matplotlib==3.10.7`
- `zsh` (for [`run_mtp_experiment_grid.sh`](run_mtp_experiment_grid.sh))

### Installation

From the workspace root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below assume `.venv` is located at `./.venv` in the workspace root (or that `.venv` is activated).

---

## 2. One Shot Reproduction

```bash
./.venv/bin/python reproduce.py
```

`reproduce.py` runs in ~10 minutes in the following order:
1. **Course Project 4 sweep** (`project4_eval.py`) and its plots (`plot_project4_results.py`).
2. **Dynamic vs. fixed MTP experiment** across the 12 configs in [`configs/model-config/course_project/mtp_experiment/`](configs/model-config/course_project/mtp_experiment/) and its plots (`plot_project4_results.py`).

### Results
- **Course Project 4 sweep outputs:**
  - `output/project4_results.csv` — comparison table across batch sizes `32`/`64`, output lengths `128`/`256`, and `baseline` vs. fixed `D=3` MTP (`p=0.8`, `p=0.6`).
  - `output/project4_summary.txt` — sweep metadata summary.
  - `output/project4_graphs/project4_summary.png` — summary plot (decode time per output token, speedup vs. baseline, peak memory, and peak-memory delta).
  - `output/project4_graphs/project4_speedup.png` — standalone speedup plot across all 4 `(batch, p)` variants.
- **Dynamic vs. fixed MTP case study outputs:**
  - `output/mtp_experiment_grid/results.csv` — comparison table across baseline, scalar fixed (`p=0.60`, `p=0.80`), and profile-based fixed vs. dynamic MTP (`3%` and `10%` improvement thresholds).
  - `output/mtp_experiment_grid/<config>.log` — per-config simulator stdout logs including `[mtp-dynamic]` and `[mtp-fixed]` selection output.
  - `output/mtp_experiment_grid/graphs/mtp_experiment_summary.png` — experiment summary (decode time, speedup, peak memory, and selected depth vs. marginal improvement).
  - `output/mtp_experiment_grid/graphs/mtp_experiment_speedup.png` — speedup bar chart across all 12 experiment configs.

---

## 3. Running Each Step Manually

### Step 1: Run the Course Project 4 Sweep

```bash
./.venv/bin/python project4_eval.py
```

This sweeps [`configs/model-config/course_project/mimo_7b_inf.yaml`](configs/model-config/course_project/mimo_7b_inf.yaml) on [`configs/hardware-config/course_project/a100_80GB_1gpu.yaml`](configs/hardware-config/course_project/a100_80GB_1gpu.yaml) across `batch` in `{32, 64}` and `output` in `{128, 256}` (`prompt = 2048`), comparing `baseline` (no `project_param` MTP block) against fixed `D = 3` MTP with `p = 0.8` and `p = 0.6`. It generates:
- `output/project4_results.csv`
- `output/project4_summary.txt`

Plot the course sweep:

```bash
./.venv/bin/python plot_project4_results.py \
  --csv output/project4_results.csv \
  --output-dir output/project4_graphs
```

This generates:
- `output/project4_graphs/project4_summary.png`
- `output/project4_graphs/project4_speedup.png`

### Step 2: Run the Dynamic vs. Fixed MTP Experiment Grid

```bash
./run_mtp_experiment_grid.sh
```

This runs the 12 MiMo-7B configs in [`configs/model-config/course_project/mtp_experiment/`](configs/model-config/course_project/mtp_experiment/) against [`configs/hardware-config/course_project/a100_80GB_1gpu.yaml`](configs/hardware-config/course_project/a100_80GB_1gpu.yaml) (`batch = 32`, `prompt = 2048`, `output = 128`). Note that `mimo_7b_inf.yaml` is only included if added to the script. It generates:
- `output/mtp_experiment_grid/results.csv`
- `output/mtp_experiment_grid/<config>.log`

Plot the experiment grid:

```bash
./.venv/bin/python plot_project4_results.py \
  --csv output/mtp_experiment_grid/results.csv \
  --output-dir output/mtp_experiment_grid/graphs
```

This generates:
- `output/mtp_experiment_grid/graphs/mtp_experiment_summary.png`
- `output/mtp_experiment_grid/graphs/mtp_experiment_speedup.png`

---

## 4. Reference Results

### Course Project 4 Sweep (`output/project4_results.csv`)

| Batch | Output | Config | Decode Time (s) | ms / Output Token | Speedup | Peak Memory (GiB) | Memory Delta (GiB) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 128 | `baseline` | 2.457 | 19.20 | 1.00x | 41.71 | — |
| 32 | 128 | `mtp_d3_p0.8` | 1.109 | 8.66 | 2.22x | 43.64 | +1.93 |
| 32 | 128 | `mtp_d3_p0.6` | 1.504 | 11.75 | 1.63x | 43.64 | +1.93 |
| 32 | 256 | `baseline` | 4.952 | 19.34 | 1.00x | 41.71 | — |
| 32 | 256 | `mtp_d3_p0.8` | 2.218 | 8.66 | 2.23x | 43.64 | +1.93 |
| 32 | 256 | `mtp_d3_p0.6` | 3.008 | 11.75 | 1.65x | 43.64 | +1.93 |
| 64 | 128 | `baseline` | 3.358 | 26.23 | 1.00x | 69.23 | — |
| 64 | 128 | `mtp_d3_p0.8` | 1.770 | 13.83 | 1.90x | 71.91 | +2.68 |
| 64 | 128 | `mtp_d3_p0.6` | 2.401 | 18.76 | 1.40x | 71.91 | +2.68 |
| 64 | 256 | `baseline` | 6.793 | 26.54 | 1.00x | 69.23 | — |
| 64 | 256 | `mtp_d3_p0.8` | 3.540 | 13.83 | 1.92x | 71.91 | +2.68 |
| 64 | 256 | `mtp_d3_p0.6` | 4.803 | 18.76 | 1.41x | 71.91 | +2.68 |

### Dynamic vs. Fixed MTP Case Study (`output/mtp_experiment_grid/results.csv`, Batch = 32, Prompt = 2048, Output = 128)

| Config | Selected Depth | Decode Time (s) | Speedup | Accepted Tok/Round | Marginal Gain | Peak Memory (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| `mimo_baseline` | — | 2.457 | 1.00x | — | — | 41.71 |
| `mimo_fixed_p060` | 4 | 1.600 | 1.54x | 2.3056 | — | 44.28 |
| `mimo_fixed_p080` | 4 | 1.097 | 2.24x | 3.3616 | — | 44.28 |
| `mimo_fixed_high_profile` | 4 | 1.052 | 2.34x | 3.5061 | — | 44.28 |
| `mimo_dynamic_high_profile` ($\epsilon=3\%$) | 3 | 0.925 | 2.66x | 3.5403 | +10.85% | 43.64 |
| `mimo_dynamic_high_profile_t10` ($\epsilon=10\%$) | 3 | 0.925 | 2.66x | 3.5403 | +10.85% | 43.64 |
| `mimo_fixed_medium_profile` | 4 | 1.252 | 1.96x | 2.9463 | — | 44.28 |
| `mimo_dynamic_medium_profile_t3` ($\epsilon=3\%$) | 3 | 1.062 | 2.31x | 3.0813 | +5.10% | 43.64 |
| `mimo_dynamic_medium_profile_t10` ($\epsilon=10\%$) | 2 | 1.116 | 2.20x | 2.5750 | +25.22% | 43.64 |
| `mimo_fixed_declining_profile` | 4 | 1.618 | 1.52x | 2.2800 | — | 44.28 |
| `mimo_dynamic_declining_profile` ($\epsilon=3\%$) | 2 | 1.261 | 1.95x | 2.2800 | +17.03% | 43.64 |
| `mimo_dynamic_declining_profile_t10` ($\epsilon=10\%$) | 2 | 1.261 | 1.95x | 2.2800 | +17.03% | 43.64 |
