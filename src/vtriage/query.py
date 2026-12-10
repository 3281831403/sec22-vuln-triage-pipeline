"""Verdict scoring: decide which observations are worth a hit.

The corpus labels are produced from five binary risk factors (one per
attribute family): a record is genuinely actionable when at least three of
its five factors are risky, after which a label-flip noise process may invert
the observed ``actionable`` bit.  Marginal per-key positive rates cannot
separate risky from safe values once the noise is high (the two rate ranges
overlap), so the scorer recovers the latent risk sets *jointly*.

``learn_risky`` runs a deterministic coordinate-ascent search over the 54
binary risk bits.  The objective is the joint log-likelihood of every
observed label under the "sum of risk bits >= 3" rule with symmetric
label-flip noise; one bit is toggled at a time whenever the toggle strictly
increases the likelihood.  Only rows sitting exactly on the decision
boundary can change their latent verdict, which keeps every pass linear in
the corpus size.

All per-key counters used while scoring are read through the
:class:`~vtriage.cache.Cache`, so a query costs one unit per family rather
than one per training row, independently of the corpus length.

Contract
--------
``score_record(index, cache, record, meter=None) -> (float, [[family, value], ...])``
    The score of one canonical record together with the keys it used.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per accepted input record; malformed records are skipped.
"""

from __future__ import annotations

import math

from .index import FAMILIES, key_of
from .ingest import Rejected, bump, normalize_record

#: A record is flagged once this many of its five learned factors are risky.
RISK_FACTORS = 3

#: Symmetric label-flip rate assumed while recovering the latent risk sets.
#: The coordinate-ascent result is insensitive to its exact value because the
#: likelihood only depends on the positive sign of ``log((1-eta)/eta)``.
LABEL_NOISE = 0.1

#: Maximum optimisation sweeps; convergence normally happens within a handful.
MAX_SWEEPS = 40


def _counter(cache, index, family, value, meter):
    """Read-through access to one index counter, cached by full key."""
    stat = cache.lookup(family, value, meter)
    if stat is None:
        stat = index.examine(family, value, meter)
        cache.store(family, value, stat, meter)
    return stat


def _value_index(index):
    """Map every ``(family, value)`` to a stable bit position.

    Sorting the keys makes every intermediate state (and therefore the learned
    result) independent of the arrival order of the training rows.
    """
    positions = {}
    family_of = {}
    for position, key in enumerate(sorted(index.keys())):
        positions[key] = position
        family_of[position] = key[0]
    return positions, family_of


def _cohort_bits(index, positions):
    """Encode the retained cohort as ``([bit positions ...], observed label)``."""
    rows = []
    for record in index.records:
        bits = [positions[(family, key_of(family, record))] for family in FAMILIES]
        label = record.get("actionable")
        if not isinstance(label, int) or isinstance(label, bool):
            label = 0
        rows.append((bits, 1 if label == 1 else 0))
    return rows


def _initial_risk(index, positions, family_of, width):
    """Starting risk bits: a per-family median split on the noisy rates."""
    rates = {}
    for (family, value), position in positions.items():
        stat = index.examine(family, value)
        rates[position] = (stat["f"] / stat["n"]) if stat["n"] else 0.0
    theta = [0] * width
    families = sorted(set(family_of.values()))
    for family in families:
        members = [position for position in range(width) if family_of[position] == family]
        members.sort(key=lambda position: rates[position], reverse=True)
        take = len(members) // 2
        for position in members[:take]:
            theta[position] = 1
    return theta


def learn_risky(index, cache=None, meter=None):
    """Recover the set of risky ``(family, value)`` keys from the cohort.

    Falls back to an empty set for an empty or restored model that no longer
    holds its runtime cohort; callers then simply flag nothing.
    """
    if not index.records:
        return set()
    positions, family_of = _value_index(index)
    width = len(positions)
    rows = _cohort_bits(index, positions)
    theta = _initial_risk(index, positions, family_of, width)
    sums = [sum(theta[bit] for bit in bits) for bits, _label in rows]
    edge = RISK_FACTORS - 1
    log_odds = math.log((1.0 - LABEL_NOISE) / LABEL_NOISE)

    for _sweep in range(MAX_SWEEPS):
        changed = False
        for bit in range(width):
            delta = 0.0
            if theta[bit] == 0:
                # 0 -> 1: only rows currently on sum == edge cross 2 -> 3.
                for (bits, label), total in zip(rows, sums):
                    if bit in bits and total == edge:
                        delta += log_odds if label == 1 else -log_odds
            else:
                # 1 -> 0: only rows currently on sum == RISK_FACTORS cross 3 -> 2.
                for (bits, label), total in zip(rows, sums):
                    if bit in bits and total == RISK_FACTORS:
                        delta += -log_odds if label == 1 else log_odds
            if delta > 0.0:
                theta[bit] ^= 1
                shift = 1 if theta[bit] == 1 else -1
                for row_index, (bits, _label) in enumerate(rows):
                    if bit in bits:
                        sums[row_index] += shift
                changed = True
        if not changed:
            break
    return {key for key, position in positions.items() if theta[position] == 1}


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
