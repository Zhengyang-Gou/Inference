"""Pure-compute profiles for one transformer layer segment.

A profile answers exactly one question: how long does a compute segment take on
one stage, **excluding** anything the online network already charges.  It must
never add a tensor-parallel or pipeline-parallel communication term: flowSim
produces that wait as a real completion event, and adding it here would count
the same delay twice.

Profiles return non-negative integer nanoseconds per layer. Linear timings
support synthetic tests; model-specific profiles use measured GPU tables.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from types import MappingProxyType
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

_LEGACY_MEASURED_EP = 32
_ATTENTION_GRID_AXES = {
    "batched_decode_2d": ("batch_size", "context_tokens"),
    "batched_prefill_2d": ("batch_size", "seq_len"),
    "chunked_prefill_2d": ("chunk_len", "prefix_len"),
}
_AUX_CURVES = (
    "embedding",
    "post_norm_and_router",
    "ep_combine_post",
    "lm_head",
)
_TimingCurve = tuple[tuple[int, int], ...]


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

    def aux_op_ns(self, op_name: str, tokens: int) -> int:
        if op_name not in _AUX_CURVES:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.aux_op",
                                         "unknown auxiliary compute operator", repr(op_name))])
        return 0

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
class _TimingGrid:
    x: tuple[int, ...]
    y: tuple[int, ...]
    ns: tuple[tuple[int, ...], ...]

    @staticmethod
    def _interval(axis: tuple[int, ...], value: int) -> tuple[int, int, int, int]:
        right = bisect_left(axis, value)
        if axis[right] == value:
            return right, right, 0, 1
        left = right - 1
        return left, right, value - axis[left], axis[right] - axis[left]

    def interpolate(self, x: int, y: int) -> int | None:
        """Return integer nanoseconds within the measured grid."""
        if not (self.x[0] <= x <= self.x[-1] and self.y[0] <= y <= self.y[-1]):
            return None
        x0, x1, dx, width = self._interval(self.x, x)
        y0, y1, dy, height = self._interval(self.y, y)
        # Keep both interpolation weights exact and round once.
        left = (height - dy) * self.ns[x0][y0] + dy * self.ns[x0][y1]
        right = (height - dy) * self.ns[x1][y0] + dy * self.ns[x1][y1]
        denominator = width * height
        return ((width - dx) * left + dx * right + denominator // 2) // denominator

    def to_document(self, x_name: str, y_name: str) -> dict:
        return {x_name: list(self.x), y_name: list(self.y), "ns": [list(row) for row in self.ns]}


@dataclass(frozen=True)
class MeasuredComputeProfile:
    """Single-layer GPU timings from measured hardware tables."""

    id: str
    model: str
    device: str
    attention_prefill: _TimingCurve
    attention_decode: _TimingCurve
    experts: _TimingCurve
    description: str
    batched_decode_2d: _TimingGrid | None = None
    batched_prefill_2d: _TimingGrid | None = None
    chunked_prefill_2d: _TimingGrid | None = None
    experts_by_local_count: Mapping[int, _TimingCurve] = field(
        default_factory=lambda: MappingProxyType({}),
        hash=False,
    )
    embedding: _TimingCurve | None = None
    post_norm_and_router: _TimingCurve | None = None
    ep_combine_post: _TimingCurve | None = None
    lm_head: _TimingCurve | None = None
    decode_batch_context: str = "mean"
    includes_communication = False

    source = "measured"

    def __post_init__(self) -> None:
        if self.decode_batch_context not in ("mean", "max"):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.decode_batch_context",
                                         "expected mean or max", repr(self.decode_batch_context))])

    def validate_decode_context(self, context_tokens: int) -> None:
        if not self.attention_decode[0][0] <= context_tokens <= self.attention_decode[-1][0]:
            self._interpolate(self.attention_decode, context_tokens, "attention_decode")

    def decode_grid_context(self, context_load: int, batch_size: int) -> int:
        """Convert a sum of contexts (mean mode) or their maximum to a grid coordinate."""
        return (context_load + batch_size // 2) // batch_size if self.decode_batch_context == "mean" else context_load

    def decode_grid_ns(self, batch_size: int, context_tokens: int) -> int | None:
        grid = self.batched_decode_2d
        if grid is None:
            return None
        # Below the smallest measured context, the batch is still weight-read bound.
        return grid.interpolate(batch_size, max(context_tokens, grid.y[0]))

    def segment_ns(
        self, segment: str, tokens: int, *, phase: str = "prefill", context_tokens: int | None = None,
    ) -> int:
        if segment == "mlp":
            return self.expert_rank_ns(tokens)
        if segment == "attention":
            return self.attention_batch_ns(phase, ((tokens, context_tokens),))
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.segment",
                                     "unknown compute segment", repr(segment))])

    def attention_batch_ns(self, phase: str, requests: Sequence[tuple[int, int | None]]) -> int:
        """Price the requests on one populated attention rank."""
        if phase not in ("prefill", "decode") or not requests or any(
            type(tokens) is not int or tokens <= 0
            or (context is not None and (type(context) is not int or context < tokens))
            or (phase == "decode" and (tokens != 1 or context is None))
            for tokens, context in requests
        ):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, "profile.attention",
                                         "expected positive queries and valid contexts, "
                                         "with one query and an explicit context per decode request")])
        normalized = [(tokens, tokens if context is None else context) for tokens, context in requests]
        if phase == "prefill":
            fresh = [tokens for tokens, context in normalized if context == tokens]
            chunked = [(tokens, context - tokens) for tokens, context in normalized if context > tokens]
            total = sum(self._prefill_ns(tokens, prefix) for tokens, prefix in chunked)
            if len(fresh) == 1:
                total += self._prefill_ns(fresh[0], 0)
            elif len(fresh) > 1:
                total += self._batched_prefill_ns(fresh)
            return total

        for _, context in normalized:
            self.validate_decode_context(context)
        if self.batched_decode_2d is not None and len(normalized) > 1:
            # The homogeneous grid represents the average KV read work in a ragged batch.
            counts = [context for _, context in normalized]
            load = sum(counts) if self.decode_batch_context == "mean" else max(counts)
            ns = self.decode_grid_ns(len(counts), self.decode_grid_context(load, len(counts)))
            if ns is not None:
                return ns
        return sum(self._interpolate(self.attention_decode, context, "attention_decode")
                   for _, context in normalized)

    def _batched_prefill_ns(self, token_counts: Sequence[int]) -> int:
        if self.batched_prefill_2d is not None:
            grid = self.batched_prefill_2d
            bs = len(token_counts)
            seq = (sum(token_counts) + bs // 2) // bs
            if grid.x[0] <= bs <= grid.x[-1] and seq <= grid.y[-1]:
                if seq >= grid.y[0]:
                    ns = grid.interpolate(bs, seq)
                    if ns is not None:
                        return ns
                elif grid.y[0] > 1 and self.attention_prefill[0][0] <= bs <= self.attention_prefill[-1][0]:
                    ns_lo = self._interpolate(self.attention_prefill, bs, "attention_prefill")
                    ns_hi = grid.interpolate(bs, grid.y[0])
                    assert ns_hi is not None
                    width = grid.y[0] - 1
                    return ns_lo + ((ns_hi - ns_lo) * (seq - 1) + width // 2) // width
        return sum(self._prefill_ns(tokens, 0) for tokens in token_counts)

    def _prefill_ns(self, tokens: int, prefix_tokens: int) -> int:
        if self.chunked_prefill_2d is not None and prefix_tokens > 0:
            grid = self.chunked_prefill_2d
            if tokens > grid.x[-1] or prefix_tokens > grid.y[-1]:
                return self._extrapolate_prefill_ns(grid, tokens, prefix_tokens)
            ns = grid.interpolate(tokens, prefix_tokens)
            if ns is not None:
                return ns
            # Tail chunks smaller than grid.x[0] still attend over the cached prefix.
            # Interpolate smoothly between (1, decode(prefix + 1)) and (grid.x[0], grid(grid.x[0], prefix)).
            if (tokens < grid.x[0] and grid.x[0] > 1
                    and grid.y[0] <= prefix_tokens <= grid.y[-1]
                    and self.attention_decode[0][0] <= prefix_tokens + 1 <= self.attention_decode[-1][0]):
                ns_lo = self._interpolate(self.attention_decode, prefix_tokens + 1, "attention_decode")
                ns_hi = grid.interpolate(grid.x[0], prefix_tokens)
                assert ns_hi is not None
                width = grid.x[0] - 1
                return ns_lo + ((ns_hi - ns_lo) * (tokens - 1) + width // 2) // width
        return self._interpolate(self.attention_prefill, tokens, "attention_prefill")

    def _extrapolate_prefill_ns(self, grid: _TimingGrid, tokens: int, prefix_tokens: int) -> int:
        def extend_prefix(chunk: int) -> int:
            prefix = min(prefix_tokens, grid.y[-1])
            edge = self._prefill_ns(chunk, prefix)
            if prefix_tokens == prefix:
                return edge
            if len(grid.y) == 1:
                # A singleton prefix axis cannot supply a measured slope.
                return edge + (prefix_tokens - prefix) * max(1, edge // (prefix + chunk))
            lower = grid.y[-2]
            slope_numerator = max(prefix - lower, edge - self._prefill_ns(chunk, lower))
            return edge + (prefix_tokens - prefix) * slope_numerator // (prefix - lower)

        boundary = min(tokens, grid.x[-1])
        edge = extend_prefix(boundary)
        if tokens == boundary:
            return edge
        if len(grid.x) == 1:
            return edge + (tokens - boundary) * max(1, edge // boundary)
        lower = grid.x[-2]
        width = boundary - lower
        prefix = min(prefix_tokens, grid.y[-1])
        slope_numerator = max(width, self._prefill_ns(boundary, prefix) - self._prefill_ns(lower, prefix))
        return edge + (tokens - boundary) * slope_numerator // width

    def expert_table(self, experts_per_rank: int | None, *, ep_size: int) -> _TimingCurve:
        """Select the measured expert curve for a placement."""
        if experts_per_rank is not None and experts_per_rank in self.experts_by_local_count:
            return self.experts_by_local_count[experts_per_rank]
        if ep_size == _LEGACY_MEASURED_EP:
            return self.experts
        raise SimulationError([_diag(
            ErrorCode.EXEC_INVALID_PROFILE, "profile.experts_by_local_count",
            "no measured expert table for this placement",
            f"EP{ep_size}, local experts={experts_per_rank}, "
            f"explicit local counts={sorted(self.experts_by_local_count)}. "
            f"The default experts table covers EP{_LEGACY_MEASURED_EP}.",
        )])

    def expert_rank_ns(
        self,
        assignments: int,
        *,
        experts_per_rank: int | None = None,
        ep_size: int = _LEGACY_MEASURED_EP,
    ) -> int:
        """Price an assignment count on one expert rank."""
        table = self.expert_table(experts_per_rank, ep_size=ep_size)
        return self._interpolate(table, assignments, "experts")

    def expert_batch_ns(
        self,
        assignments_by_rank: tuple[int, ...],
        *,
        experts_per_rank: int | None = None,
    ) -> int:
        """Price the slowest expert rank from assignment counts."""
        assignments = max(assignments_by_rank)
        if experts_per_rank is None:
            return self.expert_rank_ns(assignments)
        return self.expert_rank_ns(
            assignments, experts_per_rank=experts_per_rank, ep_size=len(assignments_by_rank),
        )

    def aux_op_ns(self, op_name: str, tokens: int) -> int:
        """Price optional auxiliary operators (embedding, router, combine post, LM head)."""
        if op_name not in _AUX_CURVES:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile.aux_op",
                                         "unknown auxiliary compute operator", repr(op_name))])
        if type(tokens) is not int or tokens <= 0:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_BATCH, f"profile.{op_name}",
                                         "token count must be a positive integer", repr(tokens))])
        curve = getattr(self, op_name)
        if curve is None:
            return 0
        if tokens > curve[-1][0]:
            # Linear extrapolation above max measured knot for linear memory-bound aux ops.
            top_x, top_ns = curve[-1]
            total = (top_ns * tokens + top_x // 2) // top_x
            return _non_negative_int(total, f"profile.{op_name}")
        return self._interpolate(curve, tokens, op_name)

    @staticmethod
    def _interpolate(points: _TimingCurve, tokens: int, name: str) -> int:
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
            "decode_batch_context": self.decode_batch_context,
            "source": self.source,
            "includes_communication": self.includes_communication,
        }
        document.update(attention_prefill=[list(p) for p in self.attention_prefill],
                        attention_decode=[list(p) for p in self.attention_decode],
                        experts=[list(p) for p in self.experts])
        for name, axes in _ATTENTION_GRID_AXES.items():
            grid = getattr(self, name)
            if grid is not None:
                document[name] = grid.to_document(*axes)
        if self.experts_by_local_count:
            document["experts_by_local_count"] = {
                str(count): [list(point) for point in points]
                for count, points in sorted(self.experts_by_local_count.items())
            }
        for name in _AUX_CURVES:
            curve = getattr(self, name)
            if curve is not None:
                document[name] = [list(point) for point in curve]
        return document


ComputeProfile = LinearComputeProfile | MeasuredComputeProfile


def _load_curve(rows: Any, path: str) -> _TimingCurve:
    if not isinstance(rows, list) or not rows:
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                     "expected a nonempty list of [tokens, ns] rows")])
    points = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                         "expected a [tokens, ns] row", repr(row))])
        tokens, ns = (_non_negative_int(value, path) for value in row)
        if not tokens or not ns or (points and tokens <= points[-1][0]):
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                         "rows require positive values and increasing token counts")])
        points.append((tokens, ns))
    return tuple(points)


def _load_grid_axis(values: Any, path: str, minimum: int) -> tuple[int, ...]:
    if not isinstance(values, list) or not values:
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                     "expected a nonempty list of axis coordinates")])
    axis = tuple(_non_negative_int(value, path) for value in values)
    if axis[0] < minimum or any(left >= right for left, right in zip(axis, axis[1:])):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                     f"coordinates must increase and be at least {minimum}")])
    return axis


def _load_timing_grid(document: Any, name: str, x_name: str, y_name: str) -> _TimingGrid:
    path = f"profile.{name}"
    if not isinstance(document, Mapping) or set(document) != {x_name, y_name, "ns"}:
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                     f"expected {x_name}, {y_name} and ns fields")])
    x = _load_grid_axis(document[x_name], f"{path}.{x_name}", 1)
    y = _load_grid_axis(document[y_name], f"{path}.{y_name}", 0 if y_name == "prefix_len" else 1)
    rows = document["ns"]
    if not isinstance(rows, list) or len(rows) != len(x) or any(
        not isinstance(row, list) or len(row) != len(y) for row in rows
    ):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"{path}.ns",
                                     f"expected a {len(x)} by {len(y)} timing matrix")])
    ns = tuple(tuple(_non_negative_int(value, f"{path}.ns") for value in row) for row in rows)
    if any(0 in row for row in ns):
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"{path}.ns",
                                     "timings must be positive")])
    return _TimingGrid(x, y, ns)


def _load_expert_tables(document: Any) -> Mapping[int, _TimingCurve]:
    path = "profile.experts_by_local_count"
    if not isinstance(document, Mapping) or not document:
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, path,
                                     "expected a nonempty mapping of local expert counts to timing tables")])
    tables = {}
    for key, rows in document.items():
        field_path = f"{path}.{key}"
        try:
            count = int(key)
        except (TypeError, ValueError, OverflowError):
            count = 0
        if (type(key) is not int and key != str(count)) or not count or count in tables:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, field_path,
                                         "local expert counts must be unique positive integers")])
        _non_negative_int(count, field_path)
        tables[count] = _load_curve(rows, field_path)
    return MappingProxyType(tables)


def _load_measured(document: Mapping[str, Any]) -> MeasuredComputeProfile:
    strings = ("id", "model", "device", "description")
    tables = ("attention_prefill", "attention_decode", "experts")
    source = document.get("source", "measured")
    optional_tables = (*_ATTENTION_GRID_AXES, "experts_by_local_count", *_AUX_CURVES)
    extra = set(document) - {*strings, *tables, *optional_tables, "kind", "source",
                             "includes_communication", "decode_batch_context"}
    if extra or source != "measured":
        raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, "profile",
                                     "invalid fields or source for a measured compute profile",
                                     f"source={source!r}, unknown={sorted(extra)}")])
    for name in strings:
        if not isinstance(document.get(name), str) or not document[name]:
            raise SimulationError([_diag(ErrorCode.EXEC_INVALID_PROFILE, f"profile.{name}",
                                         "expected a nonempty string")])
    metadata = {name: document[name] for name in strings}

    options: dict[str, Any] = {
        name: _load_timing_grid(document[name], name, *axes)
        for name, axes in _ATTENTION_GRID_AXES.items() if name in document
    }
    if "experts_by_local_count" in document:
        options["experts_by_local_count"] = _load_expert_tables(document["experts_by_local_count"])
    for name in _AUX_CURVES:
        if name in document:
            options[name] = _load_curve(document[name], f"profile.{name}")
    points_by_name = {name: _load_curve(document.get(name), f"profile.{name}") for name in tables}
    return MeasuredComputeProfile(**metadata, **points_by_name, **options,
                                  decode_batch_context=document.get("decode_batch_context", "mean"))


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
