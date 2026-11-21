"""Pure-compute profiles for one transformer layer segment.

A profile answers exactly one question: how long does a compute segment take on
one stage, **excluding** anything the online network already charges.  It must
never add a tensor-parallel or pipeline-parallel communication term: flowSim
produces that wait as a real completion event, and adding it here would count
the same delay twice.

The first version is deliberately hand-computable.  ``LinearComputeProfile``
scales with the number of tokens in the batch:

    attention_ns = attention_base_ns + attention_per_token_ns * tokens
    mlp_ns       = mlp_base_ns       + mlp_per_token_ns       * tokens

Every cost is a non-negative integer nanosecond value; there is no floating
point in the timing path and no hidden per-layer factor.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from math import sqrt
from typing import Any, Mapping, Sequence

from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = [
    "INT64_MAX",
    "SEGMENT_KINDS",
    "LinearComputeProfile",
    "MeasuredComputeProfile",
    "VidurH20ComputeProfile",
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
class MeasuredComputeProfile:
    """Single-layer GPU timings indexed by tokens, context, or local expert assignments."""

    id: str
    model: str
    device: str
    attention_prefill: tuple[tuple[int, int], ...]
    attention_decode: tuple[tuple[int, int], ...]
    experts: tuple[tuple[int, int], ...]
    description: str
    source = "measured"
    includes_communication = False

    def segment_ns(
        self, segment: str, tokens: int, *, phase: str = "prefill", context_tokens: int | None = None,
    ) -> int:
        if segment == "mlp":
            return self._interpolate(self.experts, tokens, "experts")
        if segment == "attention" and phase == "prefill":
            return self._interpolate(self.attention_prefill, tokens, "attention_prefill")
        if segment == "attention" and phase == "decode" and tokens == 1 and context_tokens is not None:
            return self._interpolate(self.attention_decode, context_tokens, "attention_decode")
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                     "measured decode attention requires one token and a context length",
                                     f"{segment}, {phase}, tokens={tokens}, context={context_tokens}")])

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
        return {
            "kind": "measured",
            "id": self.id,
            "model": self.model,
            "device": self.device,
            "attention_prefill": [list(p) for p in self.attention_prefill],
            "attention_decode": [list(p) for p in self.attention_decode],
            "experts": [list(p) for p in self.experts],
            "description": self.description,
            "source": self.source,
            "includes_communication": self.includes_communication,
        }


@dataclass(frozen=True)
class VidurH20ComputeProfile:
    """Pure-compute subset of Vidur's generic AICB predictor.

    Coefficients come from _predict_for_compute_models_by_aicb and
    _predict_for_attention_layer_models_by_aicb, with ms converted to ns.
    The dense MLP formula is a proxy for the expert work on the busiest rank.
    """

    id: str
    description: str
    source = "upstream_analytical"
    includes_communication = False

    def segment_ns(
        self, segment: str, tokens: int, *, phase: str = "prefill", context_tokens: int | None = None,
    ) -> int:
        if segment == "attention":
            return self.attention_batch_ns(phase, ((tokens, context_tokens),))
        if segment != "mlp" or type(tokens) is not int or tokens <= 0:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.mlp",
                                         "expected an MLP segment and a positive token count")])
        rounded_tokens = (tokens + 7) // 8 * 8
        # Up/down projections plus activation from Vidur's dense MLP model.
        return _non_negative_int(3_500 + 350 * rounded_tokens, "profile.mlp")

    def attention_batch_ns(
        self, phase: str, requests: Sequence[tuple[int, int | None]],
    ) -> int:
        if not requests or any(type(tokens) is not int or tokens <= 0
                               or (context is not None and context < tokens)
                               for tokens, context in requests):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.attention",
                                         "expected positive token counts and valid contexts")])
        tokens = sum(tokens for tokens, _ in requests)
        rounded_tokens = (tokens + 7) // 8 * 8
        # Vidur rounds cached context up to 64 tokens and charges the Attention
        # kernel's 10% batching overhead once when multiple requests share a rank.
        if phase == "prefill":
            cached_tokens = sum(((context - tokens + 63) // 64) * 64
                                for tokens, context in requests if context is not None)
            chunk = round(sqrt(sum(tokens * tokens for tokens, _ in requests)))
            kernel_ns = 10_000 + 10 * cached_tokens + (chunk * chunk + 50) // 100
        elif phase == "decode" and all(tokens == 1 and context is not None
                                       for tokens, context in requests):
            cached_tokens = sum(context - 1 for _, context in requests) // len(requests)
            cached_tokens = (cached_tokens + 63) // 64 * 64
            kernel_ns = 5_000 + 2_000 * len(requests) + 5 * cached_tokens
        else:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.attention",
                                         "decode requires one token and a context per request")])
        if len(requests) > 1:
            kernel_ns = (11 * kernel_ns + 5) // 10
        projections_ns = 2 * (1_000 + 100 * rounded_tokens)
        norm_ns = 300 + 30 * rounded_tokens
        kv_write_ns = 200 + 20 * tokens
        return _non_negative_int(kernel_ns + projections_ns + norm_ns + kv_write_ns,
                                 "profile.attention")

    def to_document(self) -> dict:
        return {
            "kind": "vidur-h20",
            "id": self.id,
            "source": self.source,
            "includes_communication": self.includes_communication,
            "description": self.description,
        }


ComputeProfile = LinearComputeProfile | MeasuredComputeProfile | VidurH20ComputeProfile


def _load_measured(document: Mapping[str, Any]) -> MeasuredComputeProfile:
    strings = ("id", "model", "device", "description")
    tables = ("attention_prefill", "attention_decode", "experts")
    extra = set(document) - {*strings, *tables, "kind", "source", "includes_communication"}
    if extra or document.get("source", "measured") != "measured":
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                     "invalid fields for a measured profile", repr(sorted(extra)))])
    for name in strings:
        if not isinstance(document.get(name), str) or not document[name]:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"profile.{name}",
                                         "expected a nonempty string")])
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
    return MeasuredComputeProfile(**{name: document[name] for name in strings}, **points_by_name)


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
        fields = ("id", "description")
        extra = set(document) - {*fields, "kind", "source", "includes_communication"}
        if (extra or document.get("source", VidurH20ComputeProfile.source) != VidurH20ComputeProfile.source
                or any(not isinstance(document.get(name), str) or not document[name] for name in fields)):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                         "invalid Vidur H20 profile fields", repr(sorted(extra)))])
        return VidurH20ComputeProfile(**{name: document[name] for name in fields})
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
