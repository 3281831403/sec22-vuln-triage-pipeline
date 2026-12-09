"""Deterministic vulnerability triage corpus used by the acceptance checks.

The corpus is generated from a seed only, so every check that names the same
seed and sizes sees exactly the same rows.
"""

import random

TOKENS = tuple("asset%03d.corp" % index for index in range(36))
CODES1 = ("http", "ssh", "smb", "dns", "ldap", "rdp")
CODES2 = ("INTERNAL", "PARTNER", "DMZ", "PUBLIC")
CODES3 = ("rce", "sqli", "xss", "lfi")
WATCH_CODES1 = frozenset({"rdp", "smb"})
RISK_CODES2 = frozenset({"DMZ", "PUBLIC"})
RISK_CODES3 = frozenset({"rce", "sqli"})
BAND_EDGES = ((20, 50, 80))
NUMS = ((5, 25, 44, 62, 85, 96))
TOP_BAND = "e3"


def band_of(number):
    for position, edge in enumerate(BAND_EDGES):
        if number < edge:
            return "e" + str(position)
    return "e3"


def _row(rnd, position, tokens, watched, dirty, noise):
    token = tokens[rnd.randrange(len(tokens))]
    c1 = rnd.choice(CODES1)
    c2 = rnd.choice(CODES2)
    c3 = rnd.choice(CODES3)
    number = rnd.choice(NUMS)
    points = (
        int(c1 in WATCH_CODES1)
        + int(c2 in RISK_CODES2)
        + int(c3 in RISK_CODES3)
        + int(band_of(number) == TOP_BAND)
        + int(watched[token])
    )
    label = 1 if points >= 3 else 0
    if rnd.random() < noise:
        label ^= 1
    token_raw = token.upper() if rnd.random() < dirty else token
    c1_raw = " " + c1.upper() + " " if rnd.random() < dirty else c1
    c2_raw = c2.lower() if rnd.random() < dirty else c2
    c3_raw = c3.upper() if rnd.random() < dirty else c3
    return {
        "fid": "fid%05d" % position,
        "first_seen": 1_700_000_000 + position,
        "asset": token_raw,
        "service": c1_raw,
        "exposure": c2_raw,
        "cve_class": c3_raw,
        "epss": number,
        "actionable": label,
    }


def make_corpus(seed, rows, queries, dirty=0.3, noise=0.03, focus=None):
    """Return ``(training_rows, query_rows)`` for one seed.

    ``focus`` limits the query rows to the first ``focus`` tokens, which
    produces a warm, repetitive query stream.
    """
    rnd = random.Random(seed)
    tokens = list(TOKENS)
    watched = {token: position % 4 == 0 for position, token in enumerate(tokens)}
    train = [_row(rnd, position, tokens, watched, dirty, noise) for position in range(rows)]
    query_tokens = tokens[:focus] if focus else tokens
    test = [_row(rnd, position + rows, query_tokens, watched, dirty, noise)
            for position in range(queries)]
    return train, test


def truth_of(rows):
    return {row["fid"]: row["actionable"] for row in rows}


def quality(decisions, truth):
    """Return ``(recall, precision, f1)`` of the flag column."""
    tp = fp = fn = 0
    for hit in decisions:
        wanted = truth.get(hit["iid"], 0)
        if hit["flag"] and wanted:
            tp += 1
        elif hit["flag"]:
            fp += 1
        elif wanted:
            fn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    return recall, precision, f1


def malformed_rows(count, seed=9001):
    """Rows that a strict reader must refuse."""
    out = []
    for position in range(count):
        kind = position % 6
        row = {
            "fid": "m%05d" % position,
            "first_seen": 1_700_000_000 + position,
            "asset": TOKENS[position % 20],
            "service": CODES1[0],
            "exposure": CODES2[0],
            "cve_class": CODES3[0],
            "epss": 88,
            "actionable": 1,
        }
        if kind == 0:
            del row["asset"]
        elif kind == 1:
            row["exposure"] = "PURPLE"
        elif kind == 2:
            row["epss"] = -5
        elif kind == 3:
            row["actionable"] = "yes"
        elif kind == 4:
            row["cve_class"] = "dns-tunnel"
        else:
            row["first_seen"] = 0
        out.append(row)
    return out
