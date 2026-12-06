"""Compute SLO attainment from simulated arrival, emission and completion times."""

from statistics import pstdev

from ..requests.state import RequestState
from .pipeline import _quantiles


def slo_goodput(
    records, slos, predictor, *, end_ns, demoted, oom_events, decode_peaks,
    steady_start_ns: int = 20_000_000_000, steady_end_ns: int = 45_000_000_000,
):
    peaks = {name: nbytes / 1e9 for name, nbytes in decode_peaks.items()}

    def summarize(start, end, *, include_end: bool = False):
        counts = [0, 0, 0]
        denominators = [0, 0, 0]
        samples = [[], [], []]
        good = demoted_count = requests = finished_count = 0
        demoted_times = []
        members = set()
        for record in records:
            if not start <= record.arrival_ns < end:
                continue
            members.add(record.id)
            requests += 1
            finished = record.state is RequestState.FINISHED
            finished_count += finished
            slo = slos[record.id]
            ttft = record.ttft_ns
            intervals = record.inter_token_ns()
            values = (ttft, intervals[0] if intervals else None, max(intervals[1:], default=None))
            limits = (slo.ttft_budget_ns(predictor.prefill_base_ns(record.prompt_tokens)),
                      slo.handoff_ns, slo.itl_ns)
            applicable = (True, record.max_output_tokens > 1, record.max_output_tokens > 2)
            all_met = finished
            for i, (value, limit, applies) in enumerate(zip(values, limits, applicable, strict=True)):
                if not applies:
                    continue
                denominators[i] += 1
                # Subsequent Decode ITL requires full Decode completion; a request
                # cancelled/OOMed mid-Decode must neither count as met nor pollute quantiles.
                observed = value if (i < 2 or finished) else None
                met = observed is not None and observed <= limit
                counts[i] += met
                all_met &= met
                if observed is not None:
                    samples[i].append(observed / 1e6)
            good += all_met
            if record.id in demoted:
                demoted_count += 1
                if finished:
                    demoted_times.append((record.finish_ns - record.arrival_ns) / 1e6)
        ttft_rate, handoff_rate, itl_rate = [
            met / eligible if eligible else None for met, eligible in zip(counts, denominators, strict=True)
        ]

        def _in_window(event):
            at = event.get("time_ns")
            if at is None:
                return event.get("request") in members
            return start <= at <= end if include_end else start <= at < end

        return {
            "start_ns": start, "end_ns": end, "requests": requests,
            "finished": finished_count, "all_slo_met": good,
            "ttft_meet_rate": ttft_rate,
            "handoff_meet_rate": handoff_rate,
            "subsequent_itl_meet_rate": itl_rate,
            "all_slo_meet_rate": good / requests if requests else None,
            "goodput_rps": good * 1e9 / (end - start) if end > start else 0.0,
            **{name: {"samples": len(values), "applicable": count, **_quantiles(values, (50, 90, 95, 99))}
               for name, values, count in zip(("ttft_ms", "handoff_itl_ms", "subsequent_max_itl_ms"),
                                             samples, denominators, strict=True)},
            "demoted_count": demoted_count,
            "demoted_max_completion_ms": max(demoted_times, default=None),
            "oom_events": sum(_in_window(event) for event in oom_events),
            "oom_events_by_arrival": sum(event.get("request") in members for event in oom_events),
            "peak_hbm_gb_per_rank": peaks,
            "peak_hbm_gb_stddev": pstdev(peaks.values()) if peaks else None,
            "peak_hbm_scope": "full_run",
        }

    return {
        "full": summarize(0, max(end_ns, max((r.arrival_ns + 1 for r in records), default=0)), include_end=True),
        "steady": summarize(steady_start_ns, steady_end_ns),
    }
