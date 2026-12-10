"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch once and folds the accepted observations into the
    index.  Refused rows never touch the index or its counters.

``Pipeline.query(rows) -> [hit, ...]``
    One decision per accepted query row; malformed rows are skipped.

``Pipeline.snapshot() -> bytes``
    One compact, order-independent byte string for the whole model state.

``Pipeline.restore(data) -> Pipeline``
    Rebuild a model from :meth:`snapshot` output, byte-for-byte consistent.

``Pipeline.metrics() -> dict``
    Counter mapping.

``Pipeline.report(truth=None) -> dict``
    :func:`report.build` over the last decisions.
"""

from __future__ import annotations

import json

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module

HEADER = b"VTP1"


class Pipeline:
    """Model state for one observation corpus."""

    def __init__(self, cache_capacity=cache_module.DEFAULT_CAPACITY):
        self._index = index_module.Index()
        self._cache = cache_module.Cache(self._index, cache_capacity)
        self._meter = {}
        self._hits = []

    @property
    def index(self):
        return self._index

    @property
    def cache(self):
        return self._cache

    def ingest(self, rows):
        rows = list(rows)
        batch = ingest.ingest_batch(rows, self._meter)
        accepted = batch["accepted"]
        for record in accepted:
            self._index.add(record, self._meter)
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(accepted))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(accepted), "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        self._hits = query_module.decide(self._index, self._cache, rows, self._meter)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_answered", len(self._hits))
        return self._hits

    def metrics(self):
        return dict(self._meter)

    def snapshot(self):
        # Compact, order-independent form: only the 54 family counters.
        # Totals are derivable by summing one family, so no extra keys ship.
        cells = [[family, value, cell[0], cell[1]]
                 for (family, value), cell in sorted(self._index._stats.items())]
        return HEADER + json.dumps(cells, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def restore(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad pipeline header")
        cells = json.loads(data[len(HEADER):].decode("utf-8"))
        pipe = cls()
        total = positives = 0
        for family, value, n, f in cells:
            pipe._index._stats[(family, value)] = [int(n), int(f)]
            if family == index_module.FAMILIES[0]:
                total += int(n)
                positives += int(f)
        pipe._index._total = total
        pipe._index._positives = positives
        pipe._index._generation = 0
        return pipe

    def report(self, truth=None):
        return report_module.build(
            self._hits, truth, self._meter,
            bytes=len(self.snapshot()), entries=self._index.entries())


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    snapshot = pipe.snapshot()
    summary = report_module.build(hits, truth, pipe.metrics(),
                                  bytes=len(snapshot), entries=pipe.index.entries())
    return {"decisions": hits, "report": summary, "snapshot": snapshot}
