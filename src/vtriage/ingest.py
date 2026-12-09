"""Intake: turn raw vulnerability triage rows into canonical observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: fid, first_seen, asset, service, exposure, cve_class, epss, actionable.  ``CODES1``,
    ``CODES2`` and ``CODES3`` are the accepted code sets.

``normalize_record(raw, meter=None) -> dict``
    Returns a fresh mapping with the keys in :data:`SCHEMA`, strings stripped.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row once.
"""

from __future__ import annotations

SCHEMA = ("fid", "first_seen", "asset", "service", "exposure", "cve_class", "epss", "actionable")
CODES1 = frozenset({"http", "ssh", "smb", "dns", "ldap", "rdp"})
CODES2 = frozenset({"INTERNAL", "PARTNER", "DMZ", "PUBLIC"})
CODES3 = frozenset({"rce", "sqli", "xss", "lfi"})
MAX_TIME = 4_102_444_800
MAX_NUM = 100


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and copy its fields through."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops", len(SCHEMA) * 3)
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        bump(meter, "ingest_ops")
        value = raw[name]
        if isinstance(value, str):
            value = value.strip()
        elif not isinstance(value, int):
            raise Rejected("bad:" + name)
        bump(meter, "ingest_ops")
        if isinstance(value, str) and len(value) > 64:
            raise Rejected("bad:" + name)
        out[name] = value
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse."""
    accepted = []
    rejected = []
    for position, raw in enumerate(rows):
        try:
            accepted.append(normalize_record(raw, meter))
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
    return {"accepted": accepted, "rejected": rejected}
