"""Vulnerability triage inventory index: per-key sighting and positive counters.

The index holds, for every one of the five attribute families, the number of
accepted observations sighted under each value together with how many of them
carried a positive verdict.  Only these counters are persisted, so the
snapshot stays small and is independent of the arrival order of the rows.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families:
    ``("asset", "service", "exposure", "cve_class", "band")``.

``band_of(epss) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.  ``band``
    is derived from ``epss``, every other family reads its own field.

``Index.add(record, meter=None) -> None``
    Fold one already-canonical record into the counters.

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and positive counts for that key.

``Index.entries()``, ``Index.keys()``, ``Index.dump()`` / ``Index.load()``
    Footprint and serialisation of the counters.
"""

from __future__ import annotations

import json

from .ingest import bump

FAMILIES = ("asset", "service", "exposure", "cve_class", "band")
FIELD = {"asset": "asset", "service": "service", "exposure": "exposure", "cve_class": "cve_class"}
CONF_BANDS = (20, 50, 80)
HEADER = b"VTX1"
PRIOR = 0.15


def band_of(epss):
    """Bucket a score into one of ``e0``..``e3``."""
    for position, edge in enumerate(CONF_BANDS):
        if epss < edge:
            return "e" + str(position)
    return "e3"


def key_of(family, record):
    """Value of ``family`` for a canonical record."""
    if family == "band":
        return band_of(record["epss"])
    return record[FIELD[family]]


class Index:
    """Counters keyed by ``(family, value)``; nothing else is retained."""

    def __init__(self):
        self._stats = {}
        self.records = []
        self._positives = 0
        self._total = 0
        self._generation = 0

    @property
    def generation(self):
        """Bumped on every mutating batch so caches can detect staleness."""
        return self._generation

    def add(self, record, meter=None):
        """Fold one canonical record into the five family counters."""
        label = record.get("actionable")
        if not isinstance(label, int) or isinstance(label, bool):
            label = 0
        bump(meter, "index_ops", len(FAMILIES))
        for family in FAMILIES:
            value = key_of(family, record)
            cell = self._stats.get((family, value))
            if cell is None:
                cell = [0, 0]
                self._stats[(family, value)] = cell
            cell[0] += 1
            cell[1] += label
        # Runtime-only cohort for the joint risk learner.  It is deliberately
        # excluded from dump()/snapshot(): only the 54 counters persist, so the
        # serialised model stays compact and arrival-order independent.
        self.records.append(record)
        self._total += 1
        self._positives += label
        self._generation += 1

    def examine(self, family, value, meter=None):
        cell = self._stats.get((family, value))
        if cell is None:
            return {"n": 0, "f": 0}
        bump(meter, "index_probes")
        return {"n": int(cell[0]), "f": int(cell[1])}

    def rate_of(self, family, value):
        """Smoothed positive rate for one key, falling back to the prior."""
        cell = self._stats.get((family, value))
        if cell is None:
            return PRIOR
        return (cell[1] + PRIOR * 2.0) / (cell[0] + 2.0)

    def family_rates(self, family):
        """``[(value, rate, sightings), ...]`` for one family, any order."""
        return [(value, self.rate_of(family, value), cell[0])
                for (fam, value), cell in self._stats.items() if fam == family]

    def prior(self):
        return PRIOR

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats)

    def dump(self, meter=None):
        cells = [[family, value, cell[0], cell[1]]
                 for (family, value), cell in sorted(self._stats.items())]
        payload = {"cells": cells, "n": self._total, "f": self._positives,
                   "g": self._generation}
        return HEADER + json.dumps(payload, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls()
        for family, value, n, f in payload.get("cells", []):
            instance._stats[(family, value)] = [int(n), int(f)]
        instance._total = int(payload.get("n", 0))
        instance._positives = int(payload.get("f", 0))
        instance._generation = int(payload.get("g", 0))
        return instance
