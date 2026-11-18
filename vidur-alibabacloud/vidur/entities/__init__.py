"""Public entities, imported on demand to avoid unrelated predictor side effects."""
from importlib import import_module

_MODULES = {
    "Batch": "batch", "BatchStage": "batch_stage", "Cluster": "cluster",
    "ExecutionTime": "execution_time", "Replica": "replica", "Request": "request",
    "Task": "task", "Node": "node", "Flow": "flow",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f"vidur.entities.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
