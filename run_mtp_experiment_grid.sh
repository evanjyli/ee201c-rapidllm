#!/usr/bin/env zsh
set -e

repo="$(cd "$(dirname "$0")" && pwd)"
cd "$repo"

hardware="configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
config_dir="configs/model-config/course_project/mtp_experiment"
results_dir="output/mtp_experiment_grid"
mkdir -p "$results_dir"

configs=(
  mimo_baseline.yaml
  mimo_fixed_p060.yaml
  mimo_fixed_p080.yaml
  mimo_fixed_high_profile.yaml
  mimo_dynamic_high_profile.yaml
  mimo_dynamic_high_profile_t10.yaml
  mimo_fixed_medium_profile.yaml
  mimo_dynamic_medium_profile_t3.yaml
  mimo_dynamic_medium_profile_t10.yaml
  mimo_fixed_declining_profile.yaml
  mimo_dynamic_declining_profile.yaml
  mimo_dynamic_declining_profile_t10.yaml
)

printf "config,batch,decode_time_s,total_time_s,peak_memory_gib,decode_throughput_tok_s,memory_delta_gib,selected_depth,marginal_improvement,accepted_tokens_per_round,acceptance_profile,improvement_threshold\n" > "$results_dir/results.csv"

for config in "${configs[@]}"; do
  name="${config:t:r}"
  echo "Running $name"

  ./.venv/bin/python run_perf.py \
    --hardware_config "$hardware" \
    --model_config "$config_dir/$config" \
    > "$results_dir/${name}.log"

  decode=$(grep -E "Decode Time:" output/LLM/LLM_inference_results.txt | sed -E 's/.*Decode Time: ([0-9.]+)s.*/\1/')
  total=$(grep -E "Inference Time for batch:" output/LLM/LLM_inference_results.txt | sed -E 's/.*Inference Time for batch: ([0-9.]+)s.*/\1/')
  peak=$(grep -E "Max peak memory usage|Simulated peak memory usage" output/LLM/memory-summary/memory_capacity_comparison.txt | sed -E 's/.*: ([0-9.]+) GiB.*/\1/' | tail -n 1)
  throughput=$(awk -v batch=32 -v decode="$decode" 'BEGIN { print batch/decode }')
  selected=$(grep -Eo "selected_depth=[0-9]+" "$results_dir/${name}.log" | tail -n 1 | cut -d= -f2)
  marginal=$(grep -Eo "marginal_improvement=[-0-9.]+" "$results_dir/${name}.log" | tail -n 1 | cut -d= -f2)
  accepted=$(grep -Eo "accepted_tokens_per_round=[0-9.]+" "$results_dir/${name}.log" | tail -n 1 | cut -d= -f2)

  printf "%s,32,%s,%s,%s,%s,,%s,%s,%s,%s,%s\n" "$name" "$decode" "$total" "$peak" "$throughput" "${selected:-}" "${marginal:-}" "${accepted:-}" "" "" >> "$results_dir/results.csv"
done

./.venv/bin/python - <<'PY'
import pandas as pd

path = "output/mtp_experiment_grid/results.csv"
data = pd.read_csv(path)
data["speedup_vs_baseline"] = (
    data.loc[data["config"] == "mimo_baseline.yaml", "decode_time_s"]
    if False else None
)

baseline = float(data.loc[data["config"] == "mimo_baseline", "decode_time_s"].iloc[0])
data["speedup_vs_baseline"] = baseline / data["decode_time_s"]
baseline_memory = float(data.loc[data["config"] == "mimo_baseline", "peak_memory_gib"].dropna().iloc[0]) if data.loc[data["config"] == "mimo_baseline", "peak_memory_gib"].dropna().size else float("nan")
data["memory_delta_gib"] = data["peak_memory_gib"] - baseline_memory
profiles = {
    "mimo_dynamic_high_profile": ([0.95, 0.90, 0.86], 0.03, 3),
    "mimo_dynamic_high_profile_t10": ([0.95, 0.90, 0.86], 0.10, 3),
    "mimo_dynamic_medium_profile_t3": ([0.90, 0.75, 0.75], 0.03, 3),
    "mimo_dynamic_medium_profile_t10": ([0.90, 0.75, 0.75], 0.10, 3),
    "mimo_dynamic_declining_profile": ([0.80, 0.60, 0.35], 0.03, 3),
    "mimo_dynamic_declining_profile_t10": ([0.80, 0.60, 0.35], 0.10, 3),
    "mimo_fixed_high_profile": ([0.95, 0.90, 0.82], None, 4),
    "mimo_fixed_medium_profile": ([0.90, 0.75, 0.55], None, 4),
    "mimo_fixed_declining_profile": ([0.80, 0.50, 0.20], None, 4),
}
for name, (profile, threshold, depth) in profiles.items():
    mask = data["config"] == name
    cumulative = 1.0
    accepted = 1.0
    for probability in profile:
        cumulative *= probability
        accepted += cumulative
    if not str(name).startswith("mimo_dynamic_"):
        data.loc[mask, "selected_depth"] = depth
        data.loc[mask, "accepted_tokens_per_round"] = accepted
    data.loc[mask, "acceptance_profile"] = ",".join(str(p) for p in profile)
    data.loc[mask, "improvement_threshold"] = threshold
data.to_csv(path, index=False)
print(data.to_string(index=False))
PY
