"""Request lifecycle and its illegal transitions.

The state machine is deliberately small and explicit.  A request may only move
along the edges defined here; anything else raises ``REQ_INVALID_TRANSITION``
rather than silently re-labelling the request.

::

    arrived -> pending_binding -> prefill_running -> handoff_wait -> decode_ready
             -> decoding -> finished

    any non-terminal state -> cancelled
    any non-terminal state -> timed_out
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from ..contracts import Diagnostic, ErrorCode, Identity, SimulationError, request_id

__all__ = [
    "RequestState",
    "RequestRecord",
    "TERMINAL",
]


class RequestState(str, Enum):
    ARRIVED = "arrived"
    PENDING_BINDING = "pending_binding"
    PREFILL_RUNNING = "prefill_running"
    HANDOFF_WAIT = "handoff_wait"
    DECODE_READY = "decode_ready"
    DECODING = "decoding"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


#: States from which no further progress is allowed.
TERMINAL = frozenset({RequestState.FINISHED, RequestState.CANCELLED, RequestState.TIMED_OUT})

_ALLOWED: dict[RequestState, frozenset[RequestState]] = {
    RequestState.ARRIVED: frozenset({RequestState.PENDING_BINDING, RequestState.CANCELLED, RequestState.TIMED_OUT}),
    RequestState.PENDING_BINDING: frozenset(
        {RequestState.PREFILL_RUNNING, RequestState.CANCELLED, RequestState.TIMED_OUT}
    ),
    RequestState.PREFILL_RUNNING: frozenset(
        {
            RequestState.HANDOFF_WAIT,
            RequestState.DECODE_READY,
            RequestState.FINISHED,  # a request that only needs its first token
            RequestState.CANCELLED,
            RequestState.TIMED_OUT,
        }
    ),
    RequestState.HANDOFF_WAIT: frozenset(
        {RequestState.DECODE_READY, RequestState.CANCELLED, RequestState.TIMED_OUT}
    ),
    RequestState.DECODE_READY: frozenset({RequestState.DECODING, RequestState.CANCELLED, RequestState.TIMED_OUT}),
    RequestState.DECODING: frozenset({RequestState.FINISHED, RequestState.CANCELLED, RequestState.TIMED_OUT}),
    RequestState.FINISHED: frozenset(),
    RequestState.CANCELLED: frozenset(),
    RequestState.TIMED_OUT: frozenset(),
}


@dataclass
class RequestRecord:
    id: str
    arrival_ns: int
    prompt_tokens: int
    max_output_tokens: int
    prefill_instance: str
    decode_instance: str
    state: RequestState = RequestState.ARRIVED
    token_ns: list[int] = field(default_factory=list)
    state_log: list[tuple[str, int]] = field(default_factory=list)
    cancel_reason: str = ""
    prefill_done_ns: int | None = None
    decode_start_ns: int | None = None
    finish_ns: int | None = None
    history: list[str] = field(default_factory=list)
    prefill_rank: int | None = None
    decode_rank: int | None = None
    p_hit_tokens: int = 0
    d_hit_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.REQ_UNKNOWN_BINDING,
                        path="request.id",
                        message="request id must be a non-empty string",
                    )
                ]
            )
        if self.prompt_tokens <= 0 or self.max_output_tokens <= 0:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.REQ_UNKNOWN_BINDING,
                        path=f"request.{self.id}",
                        message="prompt and output token counts must be positive",
                        detail=f"{self.prompt_tokens}/{self.max_output_tokens}",
                    )
                ]
            )
        self.state_log.append((self.state.value, self.arrival_ns))

    @property
    def identity(self) -> Identity:
        return request_id(self.id)

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def emitted(self) -> int:
        return len(self.token_ns)

    @property
    def first_token_ns(self) -> int | None:
        return self.token_ns[0] if self.token_ns else None

    @property
    def ttft_ns(self) -> int | None:
        first = self.first_token_ns
        return None if first is None else first - self.arrival_ns

    def inter_token_ns(self) -> list[int]:
        return [
            self.token_ns[index] - self.token_ns[index - 1]
            for index in range(1, len(self.token_ns))
        ]

    def move(self, state: RequestState, now_ns: int) -> None:
        allowed = _ALLOWED[self.state]
        if state not in allowed:
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.REQ_INVALID_TRANSITION,
                        path=f"request.{self.id}",
                        message="illegal request transition",
                        detail=f"{self.state.value} -> {state.value}",
                    )
                ]
            )
        self.history.append(f"{self.state.value}->{state.value}@{now_ns}")
        self.state = state
        self.state_log.append((state.value, now_ns))

    def emit_token(self, now_ns: int) -> int:
        if self.state not in (RequestState.PREFILL_RUNNING, RequestState.DECODE_READY, RequestState.DECODING):
            raise SimulationError(
                [
                    Diagnostic(
                        code=ErrorCode.REQ_INVALID_TRANSITION,
                        path=f"request.{self.id}",
                        message="token emitted outside prefill/decode",
                        detail=self.state.value,
                    )
                ]
            )
        self.token_ns.append(now_ns)
        return len(self.token_ns) - 1

    def finish(self, now_ns: int) -> None:
        self.move(RequestState.FINISHED, now_ns)
        self.finish_ns = now_ns

    def cancel(self, now_ns: int, reason: str) -> None:
        self.move(RequestState.CANCELLED, now_ns)
        self.cancel_reason = reason
        self.finish_ns = now_ns

    def timeout(self, now_ns: int, reason: str) -> None:
        self.move(RequestState.TIMED_OUT, now_ns)
        self.cancel_reason = reason
        self.finish_ns = now_ns

    def to_document(self, *, include_prefix_cache: bool = False) -> dict:
        return {
            "id": self.id,
            "request": self.identity.token,
            "arrival_ns": self.arrival_ns,
            "prompt_tokens": self.prompt_tokens,
            "max_output_tokens": self.max_output_tokens,
            "prefill_instance": self.prefill_instance,
            "decode_instance": self.decode_instance,
            **({"prefill_rank": self.prefill_rank, "decode_rank": self.decode_rank}
               if self.prefill_rank is not None else {}),
            **({"p_hit_tokens": self.p_hit_tokens, "d_hit_tokens": self.d_hit_tokens}
               if include_prefix_cache or self.p_hit_tokens or self.d_hit_tokens else {}),
            "state": self.state.value,
            "emitted_tokens": self.emitted,
            "token_ns": list(self.token_ns),
            "ttft_ns": self.ttft_ns,
            "inter_token_ns": self.inter_token_ns(),
            "prefill_done_ns": self.prefill_done_ns,
            "decode_start_ns": self.decode_start_ns,
            "finish_ns": self.finish_ns,
            "cancel_reason": self.cancel_reason,
            "history": list(self.history),
        }
