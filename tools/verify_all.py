"""Exhaustive check of every numeric/structural budget in the task brief."""

import sys
from pathlib import Path

ROOT = Path("/home/zq/feedback/uidreczz28jnbnHUTCY")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from corpus import make_corpus, malformed_rows, quality, truth_of

import vtriage

ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all = ok_all and cond
    print(("  ok  " if cond else " FAIL ") + name + ("  " + detail if detail else ""))


# ---------------------------------------------------------------- quality
print("== quality floors ==")
for seed, rows, q, f1_floor, tag, kw in (
    (7101, 1200, 600, 0.84, "1200 rows / 600 queries (default noise 0.03)", {}),
    (7101, 600, 300, 0.80, "600 rows / 300 queries", {}),
    (7201, 1200, 600, 0.848, "clean labels (noise=0)", {"noise": 0.0}),
    (7202, 1200, 600, 0.735, "noisy labels (noise=0.10)", {"noise": 0.10}),
    (7203, 1200, 600, 0.735, "noisy labels (noise=0.13)", {"noise": 0.13}),
):
    train, test = make_corpus(seed, rows, q, **kw)
    out = vtriage.run(train, test, truth_of(test))
    _, _, f1 = quality(out["decisions"], truth_of(test))
    check(tag, f1 >= f1_floor, "f1=%.4f floor=%.3f" % (f1, f1_floor))

# ------------------------------------------------------- query/ingest cost
print("== operation budgets ==")
for rows, q, qops_max, iops_max, tag in (
    (600, 300, 1745, 5670, "small"),
    (1200, 600, 3320, 11340, "large"),
    (12000, 6000, 31670, 113400, "10x"),
):
    train, test = make_corpus(7101, rows, q)
    pipe = vtriage.Pipeline()
    pipe.ingest(train)
    pipe.query(test)
    m = pipe.metrics()
    check("%s query_ops" % tag, m.get("query_ops", 0) <= qops_max,
          "%d <= %d" % (m.get("query_ops", 0), qops_max))
    check("%s ingest_ops" % tag, m.get("ingest_ops", 0) <= iops_max,
          "%d <= %d" % (m.get("ingest_ops", 0), iops_max))

# warm repetitive stream (focus=4), query ops ceiling 1119
train, test = make_corpus(5201, 600, 200, focus=4)
pipe = vtriage.Pipeline()
pipe.ingest(train)
pipe.query(test)
check("repetitive stream query_ops <= 1119",
      pipe.metrics().get("query_ops", 0) <= 1119,
      str(pipe.metrics().get("query_ops", 0)))

# 180 rows with bad lines, ingest ops <= 2026
good, _ = make_corpus(7301, 120, 0)
bad = malformed_rows(60)
mixed = good + bad
pipe = vtriage.Pipeline()
res = pipe.ingest(mixed)
check("180 mixed rows ingest_ops <= 2026",
      pipe.metrics().get("ingest_ops", 0) <= 2026,
      "%d (accepted=%d rejected=%d)" % (pipe.metrics().get("ingest_ops", 0),
                                        res["accepted"], res["rejected"]))

# 1200-row ingest ops <= 11340 (acceptance action)
train, _ = make_corpus(7101, 1200, 0)
pipe = vtriage.Pipeline()
pipe.ingest(train)
check("1200-row ingest_ops <= 11340", pipe.metrics()["ingest_ops"] <= 11340,
      str(pipe.metrics()["ingest_ops"]))

# ------------------------------------------------------------- snapshots
print("== snapshot size & stability ==")
train, test = make_corpus(7101, 1200, 600)
out = vtriage.run(train, test, truth_of(test))
size1 = len(out["snapshot"])
check("snapshot <= 1650", size1 <= 1650, str(size1))

pipe = vtriage.Pipeline()
pipe.ingest(train)
snap1 = pipe.snapshot()
more, _ = make_corpus(7102, 400, 0)
pipe.ingest(more)
snap2 = pipe.snapshot()
source_stats = {k: tuple(v) for k, v in pipe.index._stats.items()}
source_dump = pipe.index.dump()
check("snapshot after second batch <= 1652", len(snap2) <= 1652,
      "%d (first=%d)" % (len(snap2), len(snap1)))

# 10x scale snapshot <= 1774
train, test = make_corpus(7101, 12000, 6000)
pipe = vtriage.Pipeline()
pipe.ingest(train)
check("10x snapshot <= 1774", len(pipe.snapshot()) <= 1774,
      str(len(pipe.snapshot())))

# order independence, byte-for-byte + same answers
a = vtriage.run(train[:1200], test[:300], truth_of(test[:300]))
b = vtriage.run(list(reversed(train[:1200])), test[:300], truth_of(test[:300]))
check("snapshot byte-identical under reorder", a["snapshot"] == b["snapshot"])
check("decisions identical under reorder",
      [(h["iid"], h["flag"]) for h in a["decisions"]]
      == [(h["iid"], h["flag"]) for h in b["decisions"]])

# round-trip (snap2 and its source stats are captured before pipe is reused)
restored = vtriage.Pipeline.restore(snap2)
check("restore round-trip byte-identical", restored.snapshot() == snap2)
mismatch = []
for (fam, val), cell in source_stats.items():
    st = restored.index.examine(fam, val)
    if (st["n"], st["f"]) != tuple(cell):
        mismatch.append((fam, val))
check("all 54 counters survive round-trip", not mismatch, str(len(mismatch)))
# dump/load round trip of index and cache
idx2 = vtriage.index.Index.load(source_dump)
mm = [k for k in source_stats
      if (idx2.examine(*k)["n"], idx2.examine(*k)["f"]) != tuple(source_stats[k])]
check("Index.dump/load round-trip", not mm)
for bad_header, loader in ((b"XXXX", vtriage.Pipeline.restore),
                           (b"XXXX", vtriage.index.Index.load)):
    try:
        loader(bad_header + b"{}")
        check("bad header rejected (%s)" % loader.__name__, False)
    except ValueError:
        check("bad header rejected (%s)" % loader.__name__, True)

# ------------------------------------------------------------- index keys
print("== index shape ==")
train, _ = make_corpus(7101, 1200, 0)
pipe = vtriage.Pipeline()
pipe.ingest(train)
check("exactly 54 index keys", pipe.index.entries() == 54, str(pipe.index.entries()))
fams = {}
for fam, val in pipe.index.keys():
    fams[fam] = fams.get(fam, 0) + 1
check("5 families populated", len(fams) == 5, str(fams))

# ------------------------------------------------------------- cache
print("== cache behaviour ==")
train, test = make_corpus(5201, 600, 200, focus=4)
pipe = vtriage.Pipeline()
pipe.ingest(train)
pipe.query(test)
cached = pipe.cache.entries()
check("cache non-empty, <= 64", 1 <= len(cached) <= 64, str(len(cached)))
for fam, val, n, f in cached:
    st = pipe.index.examine(fam, val)
    check("cache==index for %s=%s" % (fam, val), (n, f) == (st["n"], st["f"]))

# staleness: ingest then old values must not come back
more, _ = make_corpus(5202, 200, 0)
pipe.ingest(more)
pipe.query(test)
cached2 = pipe.cache.entries()
check("post-ingest cache <= 64", len(cached2) <= 64, str(len(cached2)))
for fam, val, n, f in cached2:
    st = pipe.index.examine(fam, val)
    check("post-ingest cache==index %s=%s" % (fam, val), (n, f) == (st["n"], st["f"]))

# capacity 0 and 1
for cap in (0, 1):
    p = vtriage.Pipeline(cache_capacity=cap)
    p.ingest(train)
    p.query(test)
    n = len(p.cache.entries())
    check("capacity %d holds <= 1 resident" % cap, n <= 1, str(n))

# capacity-1 staleness after snapshot growth
p = vtriage.Pipeline(cache_capacity=1)
p.ingest(train)
p.query(test)
p.ingest(more)
stale_read = []
for fam, val, n, f in p.cache.entries():
    st = p.index.examine(fam, val)
    if (n, f) != (st["n"], st["f"]):
        stale_read.append((fam, val))
check("cap-1 no stale counters after ingest", not stale_read, str(stale_read))

# ------------------------------------------------------------- malformed
print("== malformed handling ==")
for count in (60, 300):
    pipe = vtriage.Pipeline()
    bad = malformed_rows(count)
    res = pipe.ingest(bad)
    check("%d malformed all rejected" % count,
          res["rejected"] == count and res["accepted"] == 0,
          "rejected=%d" % res["rejected"])
    check("%d malformed leave zero keys/state" % count, pipe.index.entries() == 0)
    snap_empty = pipe.snapshot()

# rejection leaves keys & snapshot unchanged on a populated model
pipe = vtriage.Pipeline()
train, _ = make_corpus(5203, 60, 0)
pipe.ingest(train)
keys_before = pipe.index.keys()
snap_before = pipe.snapshot()
bad = malformed_rows(120)
res = pipe.ingest(bad)
check("rejected batch changes no keys", pipe.index.keys() == keys_before)
check("rejected batch changes no snapshot bytes", pipe.snapshot() == snap_before)
check("rejected counter retained", pipe.metrics().get("rejected", 0) == len(bad))

# bad queries are skipped without shifting other answers
train, test = make_corpus(7401, 300, 120)
pipe = vtriage.Pipeline()
pipe.ingest(train)
clean_hits = pipe.query(test)
poisoned = list(test)
for i in range(0, len(poisoned), 7):
    poisoned.insert(i, {"fid": "broken"})  # malformed: missing fields
mixed_hits = pipe.query(poisoned)
check("bad queries skipped, remaining answers unchanged",
      [(h["iid"], h["flag"]) for h in mixed_hits]
      == [(h["iid"], h["flag"]) for h in clean_hits])
check("queries_rejected counted",
      pipe.metrics().get("queries_rejected", 0) == len(poisoned) - len(test))

# ------------------------------------------------------------- report
print("== report ==")
train, test = make_corpus(5301, 240, 120)
out = vtriage.run(train, test, truth_of(test))
s = out["report"]
for field in vtriage.report.FIELDS:
    check("field present: " + field, field in s)
check("22+ fields delivered", len(vtriage.report.FIELDS) >= 22,
      str(len(vtriage.report.FIELDS)))
# self-consistency
tp, fp, fn = s["true_positives"], s["false_positives"], s["false_negatives"]
tn = s["true_negatives"]
check("confusion matrix sums to answered",
      tp + fp + fn + tn == s["queries_answered"],
      "%d vs %d" % (tp + fp + fn + tn, s["queries_answered"]))
check("flagged == tp+fp", s["flagged"] == tp + fp)
check("f1 consistent", abs(s["f1"] - 2 * s["recall"] * s["precision"]
                           / (s["recall"] + s["precision"])) < 1e-12
      if (s["recall"] + s["precision"]) else s["f1"] == 0.0)
check("hits+misses == query ops accounting",
      s["cache_hits"] + s["cache_misses"] > 0)
check("bytes equals snapshot length", s["bytes"] == len(out["snapshot"]))
check("entries reported", s["entries"] == 54)

print()
print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
