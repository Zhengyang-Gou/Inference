"""Layer compute, local batch execution and dependency-driven timing.

``profile`` prices pure compute only.  ``graph`` expands a batch into the
segment DAG of one stage.  ``runner`` turns that DAG into events on the unified
clock and never invents a communication duration.
"""

from .graph import (
    OVERLAP_POLICIES,
    BatchSpec,
    ExecutionPlan,
    Segment,
    SegmentKind,
    build_layer_plan,
    collective_bytes,
)
from .profile import INT64_MAX, SEGMENT_KINDS, ComputeProfile, LinearComputeProfile, load_compute_profile
from .runner import ExecutionReport, LayerReady, SegmentRun, StageExecutor

__all__ = [
    "INT64_MAX",
    "OVERLAP_POLICIES",
    "SEGMENT_KINDS",
    "BatchSpec",
    "ComputeProfile",
    "ExecutionPlan",
    "ExecutionReport",
    "LayerReady",
    "LinearComputeProfile",
    "Segment",
    "SegmentKind",
    "SegmentRun",
    "StageExecutor",
    "build_layer_plan",
    "collective_bytes",
    "load_compute_profile",
]
