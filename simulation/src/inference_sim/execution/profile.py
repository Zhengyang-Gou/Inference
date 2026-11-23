"""Pure-compute profiles for one transformer layer segment.

A profile answers exactly one question: how long does a compute segment take on
one stage, **excluding** anything the online network already charges.  It must
never add a tensor-parallel or pipeline-parallel communication term: flowSim
produces that wait as a real completion event, and adding it here would count
the same delay twice.

Profiles return non-negative integer nanoseconds per layer. Linear timings
support synthetic tests. The model-specific profile accepts measured tables
or a BF16 roofline parameterized by device throughput and model geometry.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = [
    "INT64_MAX",
    "SEGMENT_KINDS",
    "LinearComputeProfile",
    "MeasuredComputeProfile",
    "ComputeProfile",
    "load_compute_profile",
]

#: Compute durations are stored as signed 64-bit nanoseconds.
INT64_MAX = (1 << 63) - 1

#: Segment names a profile must be able to price.
SEGMENT_KINDS = ("attention", "mlp")


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


def _non_negative_int(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SimulationError(
            [_diag(ErrorCode.EXEC_INVALID_PROFILE, path, "value must be an integer", repr(value))]
        )
    if value < 0:
        raise SimulationError(
            [_diag(ErrorCode.EXEC_INVALID_PROFILE, path, "value must not be negative", repr(value))]
        )
    if value > INT64_MAX:
        raise SimulationError(
            [_diag(ErrorCode.EXEC_INVALID_PROFILE, path, "value exceeds int64", repr(value))]
        )
    return value


@dataclass(frozen=True)
class LinearComputeProfile:
    """``ns = base + per_token * tokens`` for each segment kind.

    ``includes_communication`` is not configurable.  A profile that folded
    network time in would silently double count once flowSim is online, so the
    only representable value is ``False`` and it is recorded in the document.
    """

    id: str
    attention_base_ns: int
    attention_per_token_ns: int
    mlp_base_ns: int
    mlp_per_token_ns: int
    source: str = "synthetic"
    description: str = ""

    def __post_init__(self) -> None:
        for name in (
            "attention_base_ns",
            "attention_per_token_ns",
            "mlp_base_ns",
            "mlp_per_token_ns",
        ):
            _non_negative_int(getattr(self, name), f"profile.{name}")
        if not isinstance(self.id, str) or not self.id:
            raise SimulationError(
                [_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.id", "id must be a non-empty string")]
            )

    def segment_ns(
        self, segment: str, tokens: int, *, phase: str = "prefill", context_tokens: int | None = None,
    ) -> int:
        if segment not in SEGMENT_KINDS:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_PROFILE,
                        "profile.segment",
                        "unknown compute segment",
                        f"got {segment!r}; supported {list(SEGMENT_KINDS)}",
                    )
                ]
            )
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_INVALID_BATCH,
                        "profile.tokens",
                        "token count must be a positive integer",
                        repr(tokens),
                    )
                ]
            )
        if segment == "attention":
            total = self.attention_base_ns + self.attention_per_token_ns * tokens
        else:
            total = self.mlp_base_ns + self.mlp_per_token_ns * tokens
        if total > INT64_MAX:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.EXEC_OVERFLOW,
                        f"profile.{segment}",
                        "computed segment duration exceeds int64 nanoseconds",
                        f"tokens={tokens} ns={total}",
                    )
                ]
            )
        return total

    #: A profile never carries a communication term.
    includes_communication = False

    def to_document(self) -> dict:
        return {
            "kind": "linear",
            "id": self.id,
            "source": self.source,
            "includes_communication": False,
            "attention_base_ns": self.attention_base_ns,
            "attention_per_token_ns": self.attention_per_token_ns,
            "mlp_base_ns": self.mlp_base_ns,
            "mlp_per_token_ns": self.mlp_per_token_ns,
            "description": self.description,
        }


@dataclass(frozen=True)
class _RooflineCalibration:
    """Device peak rates and local BF16 tensor dimensions at TP1."""

    bf16_flops_per_second: int
    hbm_bytes_per_second: int
    hidden_size: int
    query_projection_size: int
    kv_projection_size: int
    expert_intermediate_size: int
    experts_per_rank: int

    def _kernel_ns(self, flops: int, elements: int) -> int:
        # A BF16 element occupies two bytes. Round up to the next nanosecond.
        flops_per_second = self.bf16_flops_per_second
        bytes_per_second = self.hbm_bytes_per_second
        compute_ns = (flops * 10**9 + flops_per_second - 1) // flops_per_second
        hbm_ns = (2 * elements * 10**9 + bytes_per_second - 1) // bytes_per_second
        return max(compute_ns, hbm_ns)

    def _matmul_ns(self, tokens: int, inputs: int, outputs: int, *, active_weights: int = 1) -> int:
        weights = inputs * outputs
        elements = active_weights * weights + tokens * (inputs + outputs)
        return self._kernel_ns(2 * tokens * weights, elements)

    def attention_ns(self, requests: Sequence[tuple[int, int]]) -> int:
        tokens = sum(tokens for tokens, _ in requests)
        context_tokens = sum(context for _, context in requests)
        # Each query sees the cached prefix and a causal fraction of its own chunk.
        pairs = sum(tokens * (context - tokens) + tokens * (tokens + 1) // 2
                    for tokens, context in requests)
        query = self.query_projection_size
        kv = self.kv_projection_size
        qkv_ns = self._matmul_ns(tokens, self.hidden_size, query + 2 * kv)
        # QK and PV each take two FLOPs per multiply-accumulate. GQA reads
        # the shared K and V once per request, plus the query and output tensors.
        attention_ns = self._kernel_ns(4 * query * pairs, 2 * (kv * context_tokens + query * tokens))
        output_ns = self._matmul_ns(tokens, query, self.hidden_size)
        return _non_negative_int(qkv_ns + attention_ns + output_ns, "profile.attention")

    def expert_ns(self, assignments: int, active_experts: int) -> int:
        inner = self.expert_intermediate_size
        gate_up_ns = self._matmul_ns(assignments, self.hidden_size, 2 * inner,
                                     active_weights=active_experts)
        down_ns = self._matmul_ns(assignments, inner, self.hidden_size,
                                  active_weights=active_experts)
        return _non_negative_int(gate_up_ns + down_ns, "profile.mlp")


@dataclass(frozen=True)
class MeasuredComputeProfile:
    """Single-layer GPU timings from measurements or a hardware calibration."""

    id: str
    model: str
    device: str
    attention_prefill: tuple[tuple[int, int], ...]
    attention_decode: tuple[tuple[int, int], ...]
    experts: tuple[tuple[int, int], ...]
    description: str
    calibration: _RooflineCalibration | None = None
    includes_communication = False

    @property
    def source(self) -> str:
        return "hardware_calibrated" if self.calibration is not None else "measured"

    def segment_ns(
        self, segment: str, tokens: int, *, phase: str = "prefill", context_tokens: int | None = None,
    ) -> int:
        if segment == "mlp":
            if self.calibration is None:
                return self._interpolate(self.experts, tokens, "experts")
            if type(tokens) is not int or tokens <= 0:
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.mlp",
                                             "expected a positive expert assignment count")])
            # Standalone queries only have an assignment count. Layer plans
            # pass the actual active set through expert_batch_ns.
            return self.calibration.expert_ns(tokens, min(tokens, self.calibration.experts_per_rank))
        if segment == "attention":
            if self.calibration is not None:
                return self.attention_batch_ns(phase, ((tokens, context_tokens),))
            if phase == "prefill":
                return self._interpolate(self.attention_prefill, tokens, "attention_prefill")
            if phase == "decode" and tokens == 1 and context_tokens is not None:
                return self._interpolate(self.attention_decode, context_tokens, "attention_decode")
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                     "measured decode attention requires one token and a context length",
                                     f"{segment}, {phase}, tokens={tokens}, context={context_tokens}")])

    def attention_batch_ns(self, phase: str, requests: Sequence[tuple[int, int | None]]) -> int:
        """Price one populated attention rank, sharing projection weights within the batch."""
        if self.calibration is None:
            return sum(self.segment_ns("attention", tokens, phase=phase, context_tokens=context)
                       for tokens, context in requests)
        if phase not in ("prefill", "decode") or not requests or any(
            type(tokens) is not int or tokens <= 0
            or (context is not None and (type(context) is not int or context < tokens))
            or (phase == "decode" and (tokens != 1 or context is None))
            for tokens, context in requests
        ):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.attention",
                                         "expected positive queries and valid contexts, "
                                         "with one query and an explicit context per decode request")])
        return self.calibration.attention_ns(
            [(tokens, tokens if context is None else context) for tokens, context in requests]
        )

    def expert_batch_ns(self, assignments_by_rank: tuple[int, ...], active_expert_mask: int) -> int:
        """Price the slowest expert rank from assignment counts and the global expert mask."""
        if self.calibration is None:
            return self.segment_ns("mlp", max(assignments_by_rank))
        per_rank = self.calibration.experts_per_rank
        if active_expert_mask.bit_count() == per_rank * len(assignments_by_rank):
            return self.calibration.expert_ns(max(assignments_by_rank), per_rank)
        rank_mask = (1 << per_rank) - 1
        return max(
            self.calibration.expert_ns(
                assignments, ((active_expert_mask >> (rank * per_rank)) & rank_mask).bit_count(),
            )
            for rank, assignments in enumerate(assignments_by_rank) if assignments
        )

    @staticmethod
    def _interpolate(points: tuple[tuple[int, int], ...], tokens: int, name: str) -> int:
        if not points[0][0] <= tokens <= points[-1][0]:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"profile.{name}",
                                         "token count is outside the measured range",
                                         f"{tokens}; measured interval [{points[0][0]}, {points[-1][0]}]")])
        index = bisect_left(points, tokens, key=lambda p: p[0])
        right_tokens, right_ns = points[index]
        if right_tokens == tokens:
            return right_ns
        left_tokens, left_ns = points[index - 1]
        width = right_tokens - left_tokens
        return left_ns + ((right_ns - left_ns) * (tokens - left_tokens) + width // 2) // width

    def to_document(self) -> dict:
        document = {
            "kind": "measured",
            "id": self.id,
            "model": self.model,
            "device": self.device,
            "description": self.description,
            "source": self.source,
            "includes_communication": self.includes_communication,
        }
        if self.calibration is not None:
            document["calibration"] = asdict(self.calibration)
        else:
            document.update(attention_prefill=[list(p) for p in self.attention_prefill],
                            attention_decode=[list(p) for p in self.attention_decode],
                            experts=[list(p) for p in self.experts])
        return document


ComputeProfile = LinearComputeProfile | MeasuredComputeProfile


def _load_measured(document: Mapping[str, Any]) -> MeasuredComputeProfile:
    strings = ("id", "model", "device", "description")
    tables = ("attention_prefill", "attention_decode", "experts")
    source = document.get("source", "measured")
    payload = ("calibration",) if source == "hardware_calibrated" else tables
    extra = set(document) - {*strings, *payload, "kind", "source", "includes_communication"}
    if extra or source not in ("measured", "hardware_calibrated"):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                     "invalid fields or source for a model-specific profile",
                                     f"source={source!r}, unknown={sorted(extra)}")])
    for name in strings:
        if not isinstance(document.get(name), str) or not document[name]:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"profile.{name}",
                                         "expected a nonempty string")])
    metadata = {name: document[name] for name in strings}
    if source == "hardware_calibrated":
        calibration = document.get("calibration")
        names = {field.name for field in fields(_RooflineCalibration)}
        if not isinstance(calibration, Mapping) or set(calibration) != names:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.calibration",
                                         "expected exactly the roofline fields", repr(sorted(names)))])
        values = {}
        for name in sorted(names):
            path = f"profile.calibration.{name}"
            value = _non_negative_int(calibration[name], path)
            if not value:
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                             "roofline values must be positive")])
            values[name] = value
        return MeasuredComputeProfile(**metadata, attention_prefill=(), attention_decode=(), experts=(),
                                      calibration=_RooflineCalibration(**values))

    points_by_name = {}
    for name in tables:
        field = f"profile.{name}"
        rows = document.get(name)
        if not isinstance(rows, list) or not rows:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, field,
                                         "expected a nonempty list of [tokens, ns] rows")])
        points = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, field,
                                             "expected a [tokens, ns] row", repr(row))])
            tokens, ns = (_non_negative_int(value, field) for value in row)
            if not tokens or not ns or (points and tokens <= points[-1][0]):
                raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, field,
                                             "rows require positive values and increasing token counts")])
            points.append((tokens, ns))
        points_by_name[name] = tuple(points)
    return MeasuredComputeProfile(**metadata, **points_by_name)


_PROFILE_FIELDS = {
    "kind",
    "id",
    "source",
    "includes_communication",
    "attention_base_ns",
    "attention_per_token_ns",
    "mlp_base_ns",
    "mlp_per_token_ns",
    "description",
}


def load_compute_profile(document: Mapping[str, Any]) -> ComputeProfile:
    """Build a profile from a JSON/YAML document, rejecting unknown fields."""

    if not isinstance(document, Mapping):
        raise SimulationError(
            [_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile", "profile must be a mapping")]
        )
    if document.get("includes_communication", False):
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PROFILE,
                    "profile.includes_communication",
                    "a compute profile must not contain network time",
                    "flowSim charges communication separately; folding it in double counts",
                )
            ]
        )
    if document.get("kind") == "measured":
        return _load_measured(document)
    if document.get("kind") == "vidur-h20":
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.kind",
                                     "Vidur H20 timings were replaced by a calibrated profile",
                                     "use profiles/compute/qwen3-235b-h20-bf16.json")])
    extra = sorted(set(document) - _PROFILE_FIELDS)
    if extra:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PROFILE,
                    "profile",
                    "unknown profile field",
                    ", ".join(extra),
                )
            ]
        )
    kind = document.get("kind", "linear")
    if kind != "linear":
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PROFILE,
                    "profile.kind",
                    "unsupported profile kind",
                    repr(kind),
                )
            ]
        )
    missing = [
        name
        for name in (
            "id",
            "attention_base_ns",
            "attention_per_token_ns",
            "mlp_base_ns",
            "mlp_per_token_ns",
        )
        if name not in document
    ]
    if missing:
        raise SimulationError(
            [
                _diag(
                    ErrorCode.EXEC_INVALID_PROFILE,
                    "profile",
                    "missing required profile field",
                    ", ".join(missing),
                )
            ]
        )
    return LinearComputeProfile(
        id=str(document["id"]),
        attention_base_ns=document["attention_base_ns"],
        attention_per_token_ns=document["attention_per_token_ns"],
        mlp_base_ns=document["mlp_base_ns"],
        mlp_per_token_ns=document["mlp_per_token_ns"],
        source=str(document.get("source", "synthetic")),
        description=str(document.get("description", "")),
    )
