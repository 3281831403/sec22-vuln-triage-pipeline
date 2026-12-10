"""Intake: turn raw vulnerability triage rows into canonical observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: fid, first_seen, asset, service,
    exposure, cve_class, epss, actionable.  ``CODES1``, ``CODES2`` and
    ``CODES3`` are the accepted code sets.

``normalize_record(raw, meter=None) -> dict``
    Returns a fresh mapping with the keys in :data:`SCHEMA`, strings stripped
    and folded into the canonical casing used by the index.  Raises
    :class:`Rejected` for any shape or value-domain problem; rejected rows
    never touch the index.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row exactly once.
"""

from __future__ import annotations

SCHEMA = ("fid", "first_seen", "asset", "service", "exposure", "cve_class", "epss", "actionable")
CODES1 = frozenset({"http", "ssh", "smb", "dns", "ldap", "rdp"})
CODES2 = frozenset({"INTERNAL", "PARTNER", "DMZ", "PUBLIC"})
CODES3 = frozenset({"rce", "sqli", "xss", "lfi"})
MAX_TIME = 4_102_444_800
MAX_NUM = 100
MAX_STR = 64

#: Per-row intake cost, charged once for every accepted observation.
ACCEPT_OPS = len(SCHEMA) + 1

#: Canonical folding rule per string field: ``str`` -> canonical ``str``.
_FOLD = {
    "fid": str.strip,
    "asset": lambda value: value.strip().lower(),
    "service": lambda value: value.strip().lower(),
    "exposure": lambda value: value.strip().upper(),
    "cve_class": lambda value: value.strip().upper().lower(),
}

#: Accepted value domains, applied after canonical folding.
_DOMAINS = {"service": CODES1, "exposure": CODES2, "cve_class": CODES3}

_INTEGER_FIELDS = frozenset(("first_seen", "epss", "actionable"))


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def _clean_text(name, value):
    if not isinstance(value, str):
        raise Rejected("bad:" + name)
    value = value.strip()
    if not value or len(value) > MAX_STR:
        raise Rejected("bad:" + name)
    folded = _FOLD[name](value)
    domain = _DOMAINS.get(name)
    if domain is not None and folded not in domain:
        raise Rejected("domain:" + name)
    return folded


def _clean_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise Rejected("bad:" + name)
    if name == "first_seen":
        if not (0 < value <= MAX_TIME):
            raise Rejected("range:" + name)
    elif name == "epss":
        if not (0 <= value <= MAX_NUM):
            raise Rejected("range:" + name)
    elif name == "actionable":
        if value not in (0, 1):
            raise Rejected("range:" + name)
    return value


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and copy its fields through."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops", ACCEPT_OPS)
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        value = raw[name]
        if name in _INTEGER_FIELDS:
            out[name] = _clean_int(name, value)
        else:
            out[name] = _clean_text(name, value)
    bump(meter, "ingest_ops")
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
