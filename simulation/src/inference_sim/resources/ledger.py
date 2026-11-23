"""Physical capacity ledger: the single writer of occupied and reserved bytes.

Every memory domain satisfies ``occupied + reserved + new <= capacity`` at all
times.  A reservation moves through exactly three states and never goes
backwards::

    reserved --commit--> committed --release--> released
        \\--rollback--> rolled_back

Because the ledger owns the numbers, no other module may keep its own occupancy
counter: the KV directory only holds object facts and reservation ids.

Each transition is appended to an audit log, so a run can be reconciled: every
reservation has exactly one terminal transition (commit+release or rollback),
and the sum of committed object bytes equals the domain's occupied bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from ..contracts import Diagnostic, ErrorCode, SimulationError

__all__ = [
    "RESERVED",
    "COMMITTED",
    "RELEASED",
    "ROLLED_BACK",
    "Reservation",
    "DomainState",
    "MemoryLedger",
]

RESERVED = "reserved"
COMMITTED = "committed"
RELEASED = "released"
ROLLED_BACK = "rolled_back"


def _diag(code: ErrorCode, path: str, message: str, detail: str = "") -> Diagnostic:
    return Diagnostic(code=code, path=path, message=message, detail=detail)


def _positive_int(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SimulationError(
            [_diag(ErrorCode.RES_INVALID, path, "value must be a positive integer", repr(value))]
        )
    return value


@dataclass(slots=True)
class Reservation:
    id: str
    domain: str
    bytes: int
    owner: str
    state: str = RESERVED
    note: str = ""

    def to_document(self) -> dict:
        return {
            "id": self.id,
            "domain": self.domain,
            "bytes": self.bytes,
            "owner": self.owner,
            "state": self.state,
            "note": self.note,
        }


@dataclass(slots=True)
class DomainState:
    domain: str
    capacity_bytes: int
    occupied_bytes: int = 0
    reserved_bytes: int = 0
    peak_bytes: int = 0

    @property
    def free_bytes(self) -> int:
        return self.capacity_bytes - self.occupied_bytes - self.reserved_bytes

    def to_document(self) -> dict:
        return {
            "domain": self.domain,
            "capacity_bytes": self.capacity_bytes,
            "occupied_bytes": self.occupied_bytes,
            "reserved_bytes": self.reserved_bytes,
            "free_bytes": self.free_bytes,
        }


class MemoryLedger:
    """Atomic reserve / commit / rollback / release per memory domain."""

    def __init__(self, capacities: Mapping[str, int], *, track_audit: bool = True) -> None:
        if not capacities:
            raise SimulationError(
                [_diag(ErrorCode.RES_INVALID, "ledger", "at least one memory domain is required")]
            )
        domains: dict[str, DomainState] = {}
        for name, capacity in capacities.items():
            if not isinstance(name, str) or not name:
                raise SimulationError(
                    [_diag(ErrorCode.RES_INVALID, "ledger.domain", "domain name must be a string")]
                )
            _positive_int(capacity, f"ledger.{name}.capacity")
            domains[name] = DomainState(domain=name, capacity_bytes=int(capacity))
        self._domains = domains
        self._reservations: dict[str, Reservation] = {}
        self._seq = 0
        self._version = 0
        self._track_audit = track_audit
        self._audit: list[dict] = []

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #

    @property
    def version(self) -> int:
        return self._version

    def peaks(self) -> dict[str, int]:
        return {name: state.peak_bytes for name, state in self._domains.items()}

    @property
    def domains(self) -> Mapping[str, DomainState]:
        return MappingProxyType(self._domains)

    @property
    def reservations(self) -> Mapping[str, Reservation]:
        return MappingProxyType(self._reservations)

    def domain(self, name: str) -> DomainState:
        try:
            return self._domains[name]
        except KeyError as exc:
            raise SimulationError(
                [_diag(ErrorCode.RES_INVALID, "ledger.domain", "unknown memory domain", name)]
            ) from exc

    def reservation(self, reservation_id: str) -> Reservation:
        try:
            return self._reservations[reservation_id]
        except KeyError as exc:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_UNKNOWN_RESERVATION,
                        "ledger.reservation",
                        "unknown reservation",
                        reservation_id,
                    )
                ]
            ) from exc

    def totals(self) -> dict:
        return {
            "capacity_bytes": sum(item.capacity_bytes for item in self._domains.values()),
            "occupied_bytes": sum(item.occupied_bytes for item in self._domains.values()),
            "reserved_bytes": sum(item.reserved_bytes for item in self._domains.values()),
            "reservations": len(self._reservations),
        }

    def audit(self) -> list[dict]:
        return [dict(entry) for entry in self._audit]

    # ------------------------------------------------------------------ #
    # Transitions
    # ------------------------------------------------------------------ #

    def _record(self, action: str, reservation: Reservation, **extra: Any) -> None:
        self._version += 1
        if not self._track_audit:
            return
        state = self._domains[reservation.domain]
        entry = {
            "seq": len(self._audit),
            "action": action,
            "reservation": reservation.id,
            "domain": reservation.domain,
            "bytes": reservation.bytes,
            "owner": reservation.owner,
            "state": reservation.state,
            "occupied_bytes": state.occupied_bytes,
            "reserved_bytes": state.reserved_bytes,
            "free_bytes": state.free_bytes,
        }
        entry.update(extra)
        self._audit.append(entry)

    def reserve(self, domain: str, bytes_: int, owner: str, *, note: str = "") -> Reservation:
        """Reserve ``bytes_`` atomically or fail without changing anything."""

        state = self.domain(domain)
        _positive_int(bytes_, "ledger.reserve.bytes")
        if not isinstance(owner, str) or not owner:
            raise SimulationError(
                [_diag(ErrorCode.RES_INVALID, "ledger.reserve.owner", "owner must be a non-empty string")]
            )
        if bytes_ > state.free_bytes:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_EXCEEDED,
                        f"ledger.{domain}",
                        "reservation exceeds the free capacity of the memory domain",
                        (
                            f"occupied={state.occupied_bytes} reserved={state.reserved_bytes} "
                            f"capacity={state.capacity_bytes} requested={bytes_}"
                        ),
                    )
                ]
            )
        self._seq += 1
        reservation = Reservation(
            id=f"res:{domain}#{self._seq}",
            domain=domain,
            bytes=int(bytes_),
            owner=owner,
            note=note,
        )
        state.reserved_bytes += reservation.bytes
        used = state.occupied_bytes + state.reserved_bytes
        if used > state.peak_bytes:
            state.peak_bytes = used
        self._reservations[reservation.id] = reservation
        self._record("reserve", reservation)
        return reservation

    def commit(self, reservation_id: str) -> Reservation:
        reservation = self.reservation(reservation_id)
        if reservation.state != RESERVED:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_INVALID_TRANSITION,
                        f"ledger.{reservation_id}",
                        "only a reserved entry can be committed",
                        reservation.state,
                    )
                ]
            )
        state = self._domains[reservation.domain]
        state.reserved_bytes -= reservation.bytes
        state.occupied_bytes += reservation.bytes
        reservation.state = COMMITTED
        self._record("commit", reservation)
        return reservation

    def rollback(self, reservation_id: str) -> Reservation:
        reservation = self.reservation(reservation_id)
        if reservation.state != RESERVED:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_INVALID_TRANSITION,
                        f"ledger.{reservation_id}",
                        "only a reserved entry can be rolled back",
                        reservation.state,
                    )
                ]
            )
        state = self._domains[reservation.domain]
        state.reserved_bytes -= reservation.bytes
        reservation.state = ROLLED_BACK
        self._record("rollback", reservation)
        if not self._track_audit:
            self._reservations.pop(reservation_id, None)
        return reservation

    def release(self, reservation_id: str, *, reason: str = "") -> Reservation:
        reservation = self.reservation(reservation_id)
        if reservation.state != COMMITTED:
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_INVALID_TRANSITION,
                        f"ledger.{reservation_id}",
                        "only a committed entry can be released",
                        reservation.state,
                    )
                ]
            )
        state = self._domains[reservation.domain]
        if reservation.bytes > state.occupied_bytes:
            # Never clamp to zero: an underflow means the books are wrong.
            raise SimulationError(
                [
                    _diag(
                        ErrorCode.RES_UNDERFLOW,
                        f"ledger.{reservation.domain}",
                        "releasing more bytes than the domain has occupied",
                        f"occupied={state.occupied_bytes} releasing={reservation.bytes}",
                    )
                ]
            )
        state.occupied_bytes -= reservation.bytes
        reservation.state = RELEASED
        self._record("release", reservation, reason=reason)
        if not self._track_audit:
            self._reservations.pop(reservation_id, None)
        return reservation

    # ------------------------------------------------------------------ #
    # Invariants
    # ------------------------------------------------------------------ #

    def check_invariant(self) -> list[str]:
        problems: list[str] = []
        for name, state in self._domains.items():
            if state.occupied_bytes < 0 or state.reserved_bytes < 0:
                problems.append(f"{name}: negative counter")
            if state.occupied_bytes + state.reserved_bytes > state.capacity_bytes:
                problems.append(
                    f"{name}: occupied+reserved {state.occupied_bytes}+{state.reserved_bytes} "
                    f"> capacity {state.capacity_bytes}"
                )
        for reservation in self._reservations.values():
            if reservation.state == COMMITTED and reservation.bytes <= 0:
                problems.append(f"{reservation.id}: committed with non-positive bytes")
        return problems

    def snapshot(self) -> dict:
        return {
            "domains": [self._domains[name].to_document() for name in sorted(self._domains)],
            "totals": self.totals(),
            "reservations": [
                self._reservations[key].to_document() for key in sorted(self._reservations)
            ],
            "invariant_problems": self.check_invariant(),
        }
