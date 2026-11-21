"""Stage-local FIFO shared by native Vidur and the online layer executor.

Blocked entries retain submission order; pop_ready selects the earliest eligible
entry without allowing a blocked batch to stall independent batches.
"""


class StageQueue:
    def __init__(self):
        self._items = []

    def __len__(self):
        return len(self._items)

    def append(self, item):
        self._items.append(item)

    def pop(self, index=0):
        return self._items.pop(index)

    def pop_ready(self, predicate):
        for index, item in enumerate(self._items):
            if predicate(item):
                return self._items.pop(index)
        return None
