# Copyright 2026 NanoCad lab, UCLA
# https://nanocad.ee.ucla.edu/
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
LLM Inference Simulation - Extended Graph Generation for Prefill + Decode

This module extends RAPID-LLM's LLM training simulation to support full inference
workflows including both prefill and autoregressive decode phases.
"""

import math
import os
import shutil
from typing import Any, Callable, Dict, List, Tuple, Optional
from dataclasses import dataclass

from simulate_train_graph import Graph
import llm_util

def mtp_expected_tokens(mtp_depth: int, acceptance_prob) -> float:
    depth = max(0, int(mtp_depth))
    if isinstance(acceptance_prob, (list, tuple)):
        profile = [min(1.0, max(0.0, float(p))) for p in acceptance_prob]
        if len(profile) < depth:
            profile.extend([0.0] * (depth - len(profile)))
        cumulative = 1.0
        expected = 1.0
        for probability in profile[:depth]:
            cumulative *= probability
            expected += cumulative
        return float(expected)

    p = min(1.0, max(0.0, float(acceptance_prob)))
    return float(depth + 1 if p >= 1.0 else sum(p ** i for i in range(depth + 1)))

def mtp_select_dynamic_depth(
    max_depth: int,
    acceptance_profile,
    mtp_module_time: float,
    verifier_times,
    improvement_threshold: float = 0.03,
) -> tuple:
    max_depth = max(0, int(max_depth))
    epsilon = min(1.0, max(0.0, float(improvement_threshold)))

    if isinstance(verifier_times, (list, tuple)):
        verifier_by_depth = [float(v) for v in verifier_times]
    else:
        verifier_by_depth = [float(verifier_times)] * (max_depth + 1)

    selected_depth = 0
    marginal_improvement = 0.0
    baseline_verifier = verifier_by_depth[0] if verifier_by_depth else 0.0
    baseline_round_time = max(baseline_verifier, 1e-12)
    previous_throughput = 1.0 / baseline_round_time
    selected_throughput = previous_throughput
    for depth in range(1, max_depth + 1):
        verifier_time = verifier_by_depth[depth] if depth < len(verifier_by_depth) else baseline_verifier
        round_time = float(depth) * float(mtp_module_time) + verifier_time
        throughput = mtp_expected_tokens(depth, acceptance_profile) / max(round_time, 1e-12)
        improvement = (throughput / previous_throughput) - 1.0

        if throughput >= previous_throughput * (1.0 + epsilon):
            selected_depth = depth
            selected_throughput = throughput
            marginal_improvement = improvement
            previous_throughput = throughput
            continue

        break

    return selected_depth, selected_throughput, marginal_improvement

from train_timing import LLMExecutionDispatcher

@dataclass
class InferenceConfig:
    """Configuration for inference simulation parameters."""
    batch_size: int
    seq_len: int  # prefill sequence length
    decode_len: int  # number of decode steps
    hidden_dim: int
    num_heads: int
    kv_heads: int
    intermediate_size: int
    vocab_size: int
    num_layers: int
    use_moe: bool 
    num_experts: int
    top_k: int

    
    moe_dp: int = 1  # inference expert pool expansion (used to size MoE routing group)
    pp: int = 1  # layer parallel
    tp: int = 1  # tensor parallel degree
    cp: int = 1  # context parallel degree
    tp_sp: bool = False  # sequence-parallel toggle
    # Decode sampling configuration
    sample_every: int = 32  # Sample every N decode steps

@dataclass
class DecodeSample:
    """Represents a sampled decode step with execution results."""
    step_id: int
    current_seq_len: int
    execution_time: float
    execution_energy: float
    graph_root: Any
    kv_cache_tokens: int


class DecodeGraph(Graph):
    """
    Graph builder for autoregressive decode phase.

    Extends the base Graph class to handle step-by-step token generation
    with evolving sequence lengths and KV-cache considerations.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config,
        model_config,
        time_calc_cls: Callable[..., Any],
        use_moe,
        num_experts,
        top_k,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.time_calc_cls = time_calc_cls
        self._decode_sample_root: Optional[str] = None
        self.use_moe = config.use_moe
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        # Mirror MoE configuration expected by shared GEMM utilities
        self.moe_num_experts = int(getattr(config, "num_experts", 1) or 1)
        self.moe_top_k = int(getattr(config, "top_k", 1) or 1)
        model_cfg = getattr(model_config, "model_config", None)
        self.moe_intermediate_size = int(
            getattr(model_cfg, "moe_intermediate_size", getattr(config, "intermediate_size", 0))
        )
        self.n_shared_experts = int(getattr(model_cfg, "n_shared_experts", 0) or 0)
        self.head_dim = getattr(model_cfg, "head_dim", None)
        attention_cfg = getattr(model_cfg, "attention", None)
        self.attention_type = getattr(attention_cfg, "attention_type", "mha")
        self.kv_lora_rank = getattr(attention_cfg, "kv_lora_rank", None)
        self.q_lora_rank = getattr(attention_cfg, "q_lora_rank", None)
        self.qk_nope_head_dim = getattr(attention_cfg, "qk_nope_head_dim", None)
        self.qk_rope_head_dim = getattr(attention_cfg, "qk_rope_head_dim", None)
        self.v_head_dim = getattr(attention_cfg, "v_head_dim", None)
        self.run_type = str(getattr(model_cfg, "run_type", "inference")).lower()

    # read MTP parameters and expose the draft-module energy model
    def _mtp_params(self) -> Dict[str, float]:
        params = getattr(self.model_config, "project_param", {}) or {}
        if not params and getattr(self.model_config, "model_config", None) is not None:
            params = getattr(self.model_config.model_config, "project_param", {}) or {}
        return dict(params)

    def _calculate_mtp_draft_module_energy(
        self,
        temp_time_calc: Any,
        draft_transformer_timings: Dict[str, Any],
        projection_flops: float,
        projection_hbm_bytes: float,
    ) -> float:
        # E_module = FLOPs*E/FLOP + HBM_bytes*E/byte + comm_bytes*E/byte.
        total_flops = 0.0
        total_hbm_bytes = 0.0
        total_comm_bytes = 0.0

        for operation in draft_transformer_timings.values():
            forward = getattr(operation, "forward", None)
            if forward is None:
                continue
            total_flops += float(getattr(forward, "flops", 0.0) or 0.0)
            memory_accesses = getattr(forward, "memory_accesses", {}) or {}
            total_hbm_bytes += float(memory_accesses.get("L3", 0.0) or 0.0)
            total_comm_bytes += float(getattr(forward, "comm_bytes", 0.0) or 0.0)

        total_flops += projection_flops
        total_hbm_bytes += projection_hbm_bytes

        energy_per_flop = float(temp_time_calc.core.nominal_energy_per_flop)
        energy_hbm_byte = float(temp_time_calc.DRAM.dynamic_energy_per_bit) * 8.0
        energy_comm_byte = 0.0
        if getattr(temp_time_calc.network, "energies_per_bit", None):
            energy_comm_byte = float(temp_time_calc.network.energies_per_bit[0]) * 8.0

        return (
            total_flops * energy_per_flop
            + total_hbm_bytes * energy_hbm_byte
            + total_comm_bytes * energy_comm_byte
        )

    def build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach for efficiency.

        Instead of simulating every decode step, we sample at regular intervals
        and integrate between sample points using linear interpolation.

        Returns:
            Tuple of (total_decode_time, list_of_decode_samples)
        """
        # route decode graph construction to MTP when MTP depth is enabled
        mtp_params = self._mtp_params()
        mtp_depth = int(mtp_params.get("mtp_depth", mtp_params.get("D", 0)) or 0)
        if mtp_depth > 0:
            acceptance_profile = mtp_params.get(
                "mtp_acceptance_probs",
                mtp_params.get("mtp_acceptance_profile"),
            )
            if not isinstance(acceptance_profile, (list, tuple)):
                scalar_probability = float(
                    mtp_params.get("mtp_acceptance_prob", mtp_params.get("acceptance_prob", mtp_params.get("p", 0.8)))
                    or 0.8
                )
                acceptance_profile = [scalar_probability] * mtp_depth

            return self._build_speculative_decode_graph(mtp_depth, acceptance_profile)

        # Determine decode steps we actually simulate
        sample_points = self._generate_sample_points()

        # Execute graphs at sample points
        decode_samples = []
        query_tokens = 1  # Course helper H2: new tokens per decode call (Projects 3 and 4)
        for step_id in sample_points:
            generated_tokens = step_id + 1
            total_seq_len = self.config.seq_len + generated_tokens

            gemm_shapes = llm_util.process_decode_gemm_shapes(
                self,
                batch_size=self.config.batch_size,
                current_seq_len=total_seq_len,
                d_model=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                kv_heads=self.config.kv_heads,
                intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                vocab_size=self.config.vocab_size,
                model_type=self.model_config.model_config.model_type,
                query_tokens=query_tokens,
            )

            sample_time, sample_energy = self._execute_decode_step(
                step_id=step_id,
                total_seq_len=total_seq_len,
                gemm_shapes=gemm_shapes,
                query_tokens=query_tokens,
            )

            decode_samples.append(
                DecodeSample(
                    step_id=step_id,
                    current_seq_len=total_seq_len,
                    execution_time=sample_time,
                    execution_energy=sample_energy,
                    graph_root=None,
                    kv_cache_tokens=total_seq_len,
                )
            )

        total_decode_time, total_decode_energy = self._integrate_decode_samples(decode_samples)

        return total_decode_time, total_decode_energy, decode_samples

    # model D draft passes plus one D+1-position verification pass
    def _build_speculative_decode_graph(self, mtp_depth: int, acceptance_prob):
        draft_steps = max(1, int(mtp_depth))
        verifier_query_tokens = draft_steps + 1
        first_seq_len = self.config.seq_len + 1

        temp_time_calc = self.time_calc_cls(
            hw_config=self.hw_config,
            model_config=self.model_config,
            mode="LLM",
            output_dir="./output/LLM/",
        )
        draft_shapes = llm_util.process_decode_gemm_shapes(
            temp_time_calc,
            batch_size=self.config.batch_size,
            current_seq_len=first_seq_len,
            d_model=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            kv_heads=self.config.kv_heads,
            intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
            vocab_size=self.config.vocab_size,
            model_type=self.model_config.model_config.model_type,
            query_tokens=1,
        )
        draft_transformer_timings, draft_node_breakdown = temp_time_calc._build_decode_transformer_results(
            batch_size=self.config.batch_size,
            total_seq_len=first_seq_len,
            use_moe_layer=False,
            gemm_shapes=draft_shapes,
            query_tokens=1,
        )
        projection_result = temp_time_calc.get_gemm_time(
            self.config.batch_size,
            2 * self.config.hidden_dim,
            self.config.hidden_dim,
            "mtp_projection",
        )
        projection_time = float(projection_result[0])
        projection_hbm_bytes = float(projection_result[3][3]) if projection_result[3] else 0.0
        mtp_module_time = (
            float(draft_node_breakdown["transformer_time_f"])
            + projection_time
            + float(draft_node_breakdown["linear_softmax_f"])
        )
        draft_time = float(draft_steps) * mtp_module_time

        projection_flops = float(2 * self.config.batch_size * (2 * self.config.hidden_dim) * self.config.hidden_dim)
        mtp_module_energy = self._calculate_mtp_draft_module_energy(
            temp_time_calc=temp_time_calc,
            draft_transformer_timings=draft_transformer_timings,
            projection_flops=projection_flops,
            projection_hbm_bytes=projection_hbm_bytes,
        )
        draft_energy = float(draft_steps) * mtp_module_energy

        dynamic_depth_enabled = bool(self._mtp_params().get("mtp_dynamic_depth", False))
        if dynamic_depth_enabled:
            verifier_times = []
            verifier_energies = []
            for candidate_depth in range(0, draft_steps + 1):
                candidate_verifier_shapes = llm_util.process_decode_gemm_shapes(
                    self,
                    batch_size=self.config.batch_size,
                    current_seq_len=first_seq_len,
                    d_model=self.config.hidden_dim,
                    num_heads=self.config.num_heads,
                    kv_heads=self.config.kv_heads,
                    intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                    vocab_size=self.config.vocab_size,
                    model_type=self.model_config.model_config.model_type,
                    query_tokens=candidate_depth + 1,
                )
                candidate_time, candidate_energy = self._execute_decode_step(
                    step_id=0,
                    total_seq_len=first_seq_len,
                    gemm_shapes=candidate_verifier_shapes,
                    query_tokens=candidate_depth + 1,
                )
                verifier_times.append(candidate_time)
                verifier_energies.append(candidate_energy)

            draft_steps, dynamic_throughput, marginal_improvement = mtp_select_dynamic_depth(
                max_depth=draft_steps,
                acceptance_profile=acceptance_prob,
                mtp_module_time=mtp_module_time,
                verifier_times=verifier_times,
                improvement_threshold=float(self._mtp_params().get("mtp_improvement_threshold", 0.03) or 0.03),
            )
            verifier_time = verifier_times[draft_steps]
            verifier_energy = verifier_energies[draft_steps]
            draft_time = float(draft_steps) * mtp_module_time
            draft_energy = float(draft_steps) * mtp_module_energy
            print(
                f"[mtp-dynamic] selected_depth={draft_steps} "
                f"marginal_improvement={marginal_improvement:.6f} "
                f"decode_throughput={float(dynamic_throughput):.6f} "
                f"accepted_tokens_per_round={mtp_expected_tokens(draft_steps, acceptance_prob):.6f}"
            )
        else:
            verifier_shapes = llm_util.process_decode_gemm_shapes(
                self,
                batch_size=self.config.batch_size,
                current_seq_len=first_seq_len,
                d_model=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                kv_heads=self.config.kv_heads,
                intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                vocab_size=self.config.vocab_size,
                model_type=self.model_config.model_config.model_type,
                query_tokens=draft_steps + 1,
            )
            verifier_time, verifier_energy = self._execute_decode_step(
                step_id=0,
                total_seq_len=first_seq_len,
                gemm_shapes=verifier_shapes,
                query_tokens=draft_steps + 1,
            )
            print(
                f"[mtp-fixed] selected_depth={draft_steps} "
                f"accepted_tokens_per_round={mtp_expected_tokens(draft_steps, acceptance_prob):.6f}"
            )

        expected_tokens = max(mtp_expected_tokens(draft_steps, acceptance_prob), 1.0)
        round_time = draft_time + verifier_time
        per_output_time = round_time / expected_tokens
        per_output_energy = (draft_energy + verifier_energy) / expected_tokens
        total_decode_time = (float(self.config.decode_len) / expected_tokens) * round_time
        total_decode_energy = (float(self.config.decode_len) / expected_tokens) * (draft_energy + verifier_energy)

        samples = [
            DecodeSample(
                step_id=0,
                current_seq_len=first_seq_len,
                execution_time=per_output_time,
                execution_energy=per_output_energy,
                graph_root=None,
                kv_cache_tokens=first_seq_len,
            ),
            DecodeSample(
                step_id=self.config.decode_len - 1,
                current_seq_len=self.config.seq_len + self.config.decode_len,
                execution_time=per_output_time,
                execution_energy=per_output_energy,
                graph_root=None,
                kv_cache_tokens=self.config.seq_len + self.config.decode_len,
            ),
        ]
        return total_decode_time, total_decode_energy, samples

    def _generate_sample_points(self) -> List[int]:
        """Generate decode step sample points based on sampling configuration."""
        sample_points = []

        # Always sample step 0 (first decode step)
        sample_points.append(0)

        # Sample at regular intervals
        for step_id in range(self.config.sample_every - 1, self.config.decode_len, self.config.sample_every):
            sample_points.append(step_id)

        # Always sample the last step if configured
        last_step = self.config.decode_len - 1
        if last_step not in sample_points:
            sample_points.append(last_step)

        return sorted(sample_points)

    def _execute_decode_step(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        gemm_shapes: Dict[str, Tuple[int, ...]],
        query_tokens: int = 1,
    ) -> float:
        """Execute decode step using appropriate RAPID-LLM execution mode."""

        if not self.hw_config or not self.model_config:
            raise RuntimeError("Hardware config and model config are required for decode step execution.")
        if not self.time_calc_cls:
            raise RuntimeError("time_calc_cls must be provided for decode execution.")

        temp_time_calc = self.time_calc_cls(
            hw_config=self.hw_config,
            model_config=self.model_config,
            mode="LLM",
            output_dir="./output/LLM/",
        )

        base_dir = temp_time_calc.output_dir.rstrip(os.sep)
        sample_dir = None
        if self._debug_graphs_enabled():
            sample_dir = os.path.join(base_dir, "decode_samples", f"step_{step_id:04d}")
            root_dir = os.path.dirname(sample_dir)
            if self._decode_sample_root is None:
                self._decode_sample_root = root_dir
                if os.path.isdir(root_dir):
                    shutil.rmtree(root_dir, ignore_errors=True)
            os.makedirs(sample_dir, exist_ok=True)
            gemm_shapes_file = os.path.join(sample_dir, "decode_gemm_shapes.txt")
            with open(gemm_shapes_file, "w", encoding="utf-8") as f:
                for key, shape in gemm_shapes.items():
                    f.write(f"{key}: {shape}\n")
            prev_output_dir = temp_time_calc.output_dir
            temp_time_calc.output_dir = sample_dir

        execution_graphs, energy = temp_time_calc.prepare_decode_graphs(
            batch_size=self.config.batch_size,
            total_seq_len=total_seq_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
        )
        (
            pipeline_graph,
            pipeline_root,
            _,
            _,
            transformer_graph,
            transformer_forward_root,
            transformer_backward_root,
            moe_transformer_graph,
            moe_transformer_forward_root,
            moe_transformer_backward_root,
            interconnect_params,
        ) = execution_graphs

        dispatcher = LLMExecutionDispatcher(
            time_calc=temp_time_calc,
            pipeline_graph=pipeline_graph,
            pipeline_root=pipeline_root,
            interconnect_params=interconnect_params,
            transformer_graph=transformer_graph,
            transformer_forward_root=transformer_forward_root,
            transformer_backward_root=transformer_backward_root,
            moe_transformer_graph=moe_transformer_graph,
            moe_transformer_forward_root=moe_transformer_forward_root,
            moe_transformer_backward_root=moe_transformer_backward_root,
        )

        result = dispatcher.run(temp_time_calc.execution_mode)
        if sample_dir:
            temp_time_calc.output_dir = prev_output_dir
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s, artifacts={sample_dir}"
            )
        else:
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s"
            )
        return result.total_time, energy

    def _integrate_decode_samples(self, samples: List[DecodeSample]) -> float:
        """
        Integrate execution times between sample points using linear interpolation.

        Since attention cost grows linearly, we can use trapezoid rule integration
        to get accurate total time from sparse samples.
        """
        if not samples:
            raise ValueError("No decode samples available for integration")

        total_time = 0.0
        total_energy = 0.0

        for idx, sample in enumerate(samples):
            if idx == 0:
                total_time += sample.execution_time
                total_energy += sample.execution_energy
                if self._debug_graphs_enabled():
                    print(
                        f"[decode] integration seed step {sample.step_id:02d}: "
                        f"time={sample.execution_time:.4f}s, energy={sample.execution_energy:.4f}J"
                    )
                continue

            prev_sample = samples[idx - 1]
            step_gap = sample.step_id - prev_sample.step_id
            if step_gap <= 0:
                raise ValueError("Sample points must be strictly increasing")

            midpoint = 0.5 * (prev_sample.execution_time + sample.execution_time)
            segment_time = midpoint * step_gap
            total_time += segment_time

            midpoint_energy = 0.5 * (prev_sample.execution_energy + sample.execution_energy)
            segment_energy = midpoint_energy * step_gap
            total_energy += segment_energy

            print(
                f"[decode] integration segment {prev_sample.step_id}->{sample.step_id}: "
                f"width={step_gap}, midpoint={midpoint:.4f}s, contribution={segment_time:.4f}s"
            )

        last_sample = samples[-1]
        remaining_steps = self.config.decode_len - (last_sample.step_id + 1)
        if remaining_steps > 0:
            tail_time = remaining_steps * last_sample.execution_time
            total_time += tail_time
            total_energy += remaining_steps * last_sample.execution_energy
            print(
                f"[decode] integration tail from {last_sample.step_id} covering {remaining_steps} steps: "
                f"contribution={tail_time:.4f}s"
            )

        print(
            f"[decode] total interpolated decode time: {total_time:.4f}s, energy: {total_energy:.4f}J "
            f"from {len(samples)} samples"
        )

        return total_time, total_energy

    def _debug_graphs_enabled(self) -> bool:
        flag = os.environ.get("RAPID_VISUALIZE_GRAPHS")
        if flag is None:
            return False
        return flag.strip().lower() not in {"", "0", "false", "no"}



class InferenceEngine:
    """
    Main orchestrator for complete LLM inference simulation.

    Manages the transition from prefill to decode phases and coordinates
    the overall inference execution using existing RAPID-LLM infrastructure.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config=None,
        model_config=None,
        *,
        time_calc_cls: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.prefill_graph: Optional[Graph] = None
        self.decode_graph: Optional[DecodeGraph] = None
        self.time_calc_cls = time_calc_cls


    def _build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach with proper RAPID-LLM integration.

        Returns:
            Tuple of (total_decode_time, decode_samples)
        """
        if self.time_calc_cls is None:
            raise RuntimeError("InferenceEngine requires time_calc_cls for decode graph building.")

        self.decode_graph = DecodeGraph(
            config=self.config,
            mode="inference",
            dp=1,
            pp=self.config.pp,
            tp=self.config.tp,
            cp=self.config.cp,
            ep=self.config.moe_dp,
            comp_times={},
            comm_metadata={},
            misc_metadata={
                "sequence_parallel": self.config.tp_sp,
            },
            hw_config=self.hw_config,
            model_config=self.model_config,
            time_calc_cls=self.time_calc_cls,
            use_moe=self.config.use_moe,
            num_experts=self.config.num_experts,
            top_k=self.config.top_k,
        )

        return self.decode_graph.build_decode_graph()
