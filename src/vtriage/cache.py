"""Read-through store for index counters.

The cache is a bounded, read-through front store in front of the index it is
bound to.  Keys are the full ``(family, value)`` pair, so the same value in
two families can never share a slot.  Residents are evicted in insertion
(FIFO) order once the capacity is reached; a capacity of zero stores nothing.
Every resident also remembers the index generation it was filled at, so
counters taken before an ingest are never handed back afterwards.

Contract
--------
``Cache(index, capacity=64)``
    Store in front of the index it is bound to.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` on a miss / stale resident.  One
    ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts ``stat`` under ``(family, value)``.

``entries() -> [(family, value, n, f), ...]``
    Current, non-stale residents in read order.
"""

from __future__ import annotations

import json

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"VTC1"


class Cache:
    """Front store of per-key counters with FIFO eviction and staleness."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(0, int(capacity))
        self._items = {}

    # -- internals -------------------------------------------------------
    def _generation(self):
        return getattr(self._index, "generation", 0)

    def _purge_stale(self):
        generation = self._generation()
        stale = [key for key, slot in self._items.items() if slot["gen"] != generation]
        for key in stale:
            del self._items[key]

    # -- public API ------------------------------------------------------
    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        key = (family, value)
        slot = self._items.get(key)
        if slot is None or slot["gen"] != self._generation():
            if slot is not None:
                del self._items[key]
            bump(meter, "cache_misses")
            return None
        bump(meter, "cache_hits")
        return slot["stat"]

    def store(self, family, value, stat, meter=None):
        if self._capacity == 0:
            return
        key = (family, value)
        slot = {"family": family, "value": value,
                "stat": dict(stat), "gen": self._generation()}
        if key in self._items:
            del self._items[key]
        self._items[key] = slot
        while len(self._items) > self._capacity:
            oldest = next(iter(self._items))
            del self._items[oldest]

    def peek(self, family, value):
        slot = self._items.get((family, value))
        if slot is None or slot["gen"] != self._generation():
            return None
        return slot["stat"]

    def clear(self):
        self._items.clear()

    def entries(self):
        self._purge_stale()
        return [(slot["family"], slot["value"], slot["stat"]["n"], slot["stat"]["f"])
                for slot in self._items.values()]

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data, index):
        if not data.startswith(HEADER):
            raise ValueError("bad cache header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls(index)
        for family, value, n, f in payload:
            instance.store(family, value, {"n": int(n), "f": int(f)})
        return instance
