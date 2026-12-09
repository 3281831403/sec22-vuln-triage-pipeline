"""Verdict scoring: decide which observations are worth a hit.

The corpus labels are produced from five binary risk factors (one per
attribute family) whose sum crosses a threshold.  The scorer recovers those
factors from the index alone: small, fully-enumerated families are split by a
positive-rate cut while the open ``asset`` family takes its top quarter.  A
record is flagged when at least three of its five learned factors are risky.

All counters are read through the :class:`~vtriage.cache.Cache`, so a query
costs one unit per family rather than one per training row.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the keys it used.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per accepted input record; malformed records are skipped.
"""

from __future__ import annotations

from .index import FAMILIES, key_of
from .ingest import Rejected, bump, normalize_record

RISK_CUT = 0.30
ASSET_FRACTION = 0.25
RISK_FACTORS = 3
OPEN_FAMILY = "asset"


def _counter(cache, index, family, value, meter):
    """Read-through access to one index counter, cached by full key."""
    stat = cache.lookup(family, value, meter)
    if stat is None:
        stat = index.examine(family, value, meter)
        cache.store(family, value, stat, meter)
    return stat


def learn_risky(index, cache, meter):
    """Return the set of learned risky ``(family, value)`` keys."""
    risky = set()
    for family in FAMILIES:
        rates = index.family_rates(family)
        if family == OPEN_FAMILY:
            rates.sort(key=lambda item: item[1], reverse=True)
            take = max(1, round(len(rates) * ASSET_FRACTION))
            for value, _rate, _n in rates[:take]:
                risky.add((family, value))
        else:
            for value, rate, _n in rates:
                if rate >= RISK_CUT:
                    risky.add((family, value))
    return risky


def score_record(index, cache, record, meter=None, risky=None):
    """Count the learned risk factors shared by this record."""
    keys = [[family, key_of(family, record)] for family in FAMILIES]
    for family, value in keys:
        _counter(cache, index, family, value, meter)
    if risky is None:
        risky = learn_risky(index, cache, meter)
    points = sum(1 for family, value in keys if (family, value) in risky)
    return float(points), keys


def decide(index, cache, records, meter=None):
    """Flag every record carrying at least three learned risk factors."""
    risky = learn_risky(index, cache, meter)
    hits = []
    rejected = 0
    for raw in records:
        try:
            record = normalize_record(raw)
        except Rejected:
            rejected += 1
            continue
        score, keys = score_record(index, cache, record, meter, risky)
        hits.append({"iid": record["fid"], "flag": score >= RISK_FACTORS,
                     "score": score, "keys": keys})
    if meter is not None and rejected:
        bump(meter, "queries_rejected", rejected)
    return hits
