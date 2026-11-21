"""Runtime collective communication (stage D).

``SimCclPlanner`` wraps the SimCCL planner ABI (collective -> channel/chunk
point-to-point flows). ``CommunicationManager`` maps a stage C communication
domain to a planner, allocates globally unique operation/flow/tag ids, submits
the flows to the unified clock and completes each operation when all of its
flows finish.

``prev`` is recorded as data precedence but never gated: a ring's predecessor
relation is cyclic, so only SimCCL's chunk chain (``parent_flow_id``) is used as
a scheduling edge. See ``simulation/docs/inference/interfaces.md``.
"""

from .collectives import CommunicationManager, Operation, OperationFlow
from .planner import (
    SC_PLAN_ABI_VERSION,
    CollectivePlan,
    PlannedFlow,
    PlannerError,
    SimCclPlanner,
    load_planner_library,
)

__all__ = [
    "SC_PLAN_ABI_VERSION",
    "CollectivePlan",
    "CommunicationManager",
    "Operation",
    "OperationFlow",
    "PlannedFlow",
    "PlannerError",
    "SimCclPlanner",
    "load_planner_library",
]
