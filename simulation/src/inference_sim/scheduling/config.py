"""Parameters and SLOs shared by the online schedulers and metrics."""

from dataclasses import dataclass

DECODE_RESERVE_MODES = ("oracle_full", "dynamic_paged")
LENGTH_ESTIMATORS = ("rolling", "oracle")


@dataclass(frozen=True)
class SloSpec:
    ttft_ns: int = 1_000_000_000
    handoff_ns: int = 220_000_000
    itl_ns: int = 125_000_000
    ttft_mode: str = "prompt_aware"
    ttft_min_ns: int = 1_000_000_000
    ttft_scale: float = 2.8

    def ttft_budget_ns(self, prefill_base_ns: int) -> int:
        if self.ttft_mode == "fixed":
            return self.ttft_ns
        return max(self.ttft_min_ns, round(self.ttft_scale * prefill_base_ns))


@dataclass(frozen=True)
class JointSchedulingConfig:
    window_ns: int = 15_000_000
    mem_safety_margin: float = 0.05
    mem_barrier_eps: float = 0.05
    slo_barrier_eps: float = 0.05
    itl_guard_margin_ns: int = 5_000_000
    weights: tuple[float, float, float, float, float] = (1.0, 1.0, 0.5, 0.4, 0.6)
    utility_size_exp: float = 0.7
    local_search_rounds: int = 2
    starve_mult: float = 3.0
    bw_ewma_alpha: float = 0.25
    pipe_headroom_weight: float = 0.5
    demote_tolerance_ns: int = 10_000_000
    urgent_slack_ratio: float = 0.25
    tier_watermarks: tuple[float, float, float] = (1.0, 0.75, 0.40)
    norm_backlog_weight: float = 0.7
    demote_min_service_blocks: int = 20
    demote_min_service_ns: int = 50_000_000
    telemetry_window_ns: int = 20_000_000
    open_loop: bool = False
    endpoint_gate: bool = True
    length_estimator: str = "rolling"
    max_window_active_eval: int = 16
    max_window_expired_eval: int = 8
    decode_count_weight: float = 0.25
    length_prior_mean: float = 333.0
    length_prior_std: float = 120.0
    steady_start_ns: int = 20_000_000_000
    steady_end_ns: int = 45_000_000_000
    llm_d_peak_prefill_tokens_per_second: float | None = None
    dynamo_overlap_credit: float = 1.0
    dynamo_overlap_decay: float = 0.0
    sglang_cache_affinity_min_matched_tokens: int = 1024
    sglang_cache_affinity_min_match_ratio: float | None = None

    @staticmethod
    def inflight_cap_bytes(line_rate_bytes_per_ns: float) -> int:
        return (8 if line_rate_bytes_per_ns >= 25 else 4) * 1024**2
