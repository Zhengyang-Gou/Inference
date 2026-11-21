"""Scheduling policies (stage J/K): decisions over pending work.

The scheduling package issues *decisions* - which pending KV block may be
admitted first (stage J) and which P/D binding a window commits (stage K).
Execution state stays with the owning modules: the network gate admits, the
resource ledger transacts, the pipeline executes.
"""

from .kv import SloKvOrderer, SloOrderPolicy

__all__ = ["SloKvOrderer", "SloOrderPolicy"]
