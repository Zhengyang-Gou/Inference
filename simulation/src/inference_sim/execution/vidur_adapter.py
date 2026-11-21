"""Native Vidur batch input and stage FIFO, without its time predictor.

The source bundled with this SimAI tree is reused in place. This adapter neither
creates request state nor calls Vidur's request/token lifecycle callbacks.
"""
from pathlib import Path
import sys
from ..contracts import Diagnostic, ErrorCode, SimulationError


def _enable_vidur():
    root = Path(__file__).resolve().parents[3] / "vidur-alibabacloud"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def stage_queue():
    _enable_vidur()
    from vidur.stage_queue import StageQueue
    return StageQueue()


def batch_spec(batch, *, stage, id_text=None):
    _enable_vidur()
    from vidur.entities import Batch, Request
    from .graph import BatchSpec
    def invalid(message):
        raise SimulationError([Diagnostic(code=ErrorCode.EXEC_INVALID_BATCH,
            path="execution.vidur_batch", message=message)])
    if not isinstance(batch, Batch):
        invalid("expected a native Vidur Batch")
    requests = tuple(batch.requests)
    counts = tuple(batch.num_tokens)
    if not requests or len(requests) != len(counts):
        invalid("Vidur batch requests and token counts must have equal nonzero length")
    if any(not isinstance(r, Request) for r in requests):
        invalid("Vidur batch contains an invalid Request")
    if len({r.id for r in requests}) != len(requests):
        invalid("Vidur batch contains duplicate Request identities")
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in counts):
        invalid("Vidur token counts must be positive integers")
    if sum(counts) != batch.total_num_tokens:
        invalid("Vidur cached total differs from its token counts")
    phases = {"decode" if r.is_prefill_complete else "prefill" for r in requests}
    if len(phases) != 1:
        invalid("mixed prefill/decode batches are not supported in stage E")
    for request, count in zip(requests, counts):
        if request.completed or (not request.is_prefill_complete and count >
                request.num_prefill_tokens - request.num_processed_tokens):
            invalid("Vidur token count exceeds the remaining request work")
        if request.is_prefill_complete and count != 1:
            invalid("stage E decode batches execute one token per request")
    return BatchSpec(id=id_text or f"vidur/{batch.replica_id}/{batch.id}", stage=stage,
                     tokens=sum(counts), phase=next(iter(phases)),
                     vidur_batch_id=batch.id, vidur_request_ids=tuple(r.id for r in requests),
                     vidur_num_tokens=counts)
