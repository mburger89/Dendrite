#!/usr/bin/env python3
"""Markdown tables from the results.json of `dendrite-check quick-eval`."""
import json
import sys

RATE = 165e9  # bytes per second the Mac's memory gives
results = json.load(open(sys.argv[1]))
# A second run's results may follow; its full table and 64K rows are the same.
for more in sys.argv[2:]:
    have = {(r["name"], r["rank"], r["candidates"]) for r in results}
    results += [r for r in json.load(open(more)) if (r["name"], r["rank"], r["candidates"]) not in have]
full = results[0]
keys = list(full["groups"])
guesses = sorted(k for k in keys if k.startswith("guess "))
kinds = [k for k in keys if k != "all" and k not in guesses]


def share(r, key, a, b):
    g = r["groups"][key]
    return 100 * g[a] / g[b] if g[b] else float("nan")


def agree(r, key):
    return share(r, key, 1, 0)


def label(r):
    s = r["name"]
    if r["rank"]:
        s += f" r{r['rank']}"
    if r["candidates"]:
        s += f" K{r['candidates']}"
    return s


def passes(r):
    return (min(agree(r, k) for k in kinds) >= 97 and r["bytes"] <= full["bytes"] / 4 and r["memory"] <= 0.4e9)


print("Bar: >= 97 %% in every kind, <= %.1f MB read, <= 400 MB extra.\n" % (full["bytes"] / 4e6))
print("## All candidates\n")
print("| candidate | agree all | worst kind | = text's token (full table %.1f) | MB read | ms at 165 GB/s | extra MB | passes |" % share(full, "all", 3, 2))
print("|---|--:|---|--:|--:|--:|--:|---|")
for r in results:
    worst = min(kinds, key=lambda k: agree(r, k))
    print(f"| {label(r)} | {agree(r, 'all'):.2f} | {agree(r, worst):.2f} {worst} | {share(r, 'all', 3, 2):.2f} | {r['bytes'] / 1e6:.1f} "
          f"| {r['bytes'] / RATE * 1000:.2f} | {r['memory'] / 1e6:.0f} | {'yes' if passes(r) else ''} |")

ok = [r for r in results[1:] if passes(r)]
within = [r for r in results[1:] if r["bytes"] <= full["bytes"] / 4 and r["memory"] <= 0.4e9]
best = max(ok or within, key=lambda r: (min(agree(r, k) for k in kinds), agree(r, "all")))
cheap = min(ok, key=lambda r: r["bytes"]) if ok else None
print("\nPassing:", len(ok), "| best:", label(best), "| cheapest passing:", label(cheap) if cheap else "none")

# The rows shown per kind and per guess: the plan's candidates at their best, then those that pass.
SHOWN = [("first 64K ids", 0, 0), ("table 2-bit, blocks of 32", 0, 0), ("table 2-bit, blocks of 64", 0, 256),
         ("table 3-bit, blocks of 32", 0, 0), ("plain 8-bit", 1024, 256), ("centred 4-bit rotated", 1024, 256),
         ("weighted 0.01 8-bit", 1024, 256), ("weighted 0.01 4-bit rotated", 512, 256), ("weighted 0.01 4-bit rotated", 1024, 256),
         ("weighted 0.01 4-bit rotated", 1024, 512), ("weighted 0.01 4-bit rotated", 1536, 256),
         ("weighted 1000 states 4-bit rotated", 1024, 1024), ("head norm 4-bit rotated", 1536, 1024),
         ("table 1-bit, blocks of 64 + exact", 0, 128),
         ("table 1-bit, blocks of 64, less the mean row, turned + exact", 0, 128),
         ("table 1-bit, blocks of 64, less the mean row, turned, 4-bit state + exact", 0, 128),
         ("table 1-bit, blocks of 256, less the mean row, turned + exact", 0, 64),
         ("table 1-bit, blocks of 256, less the mean row, turned + exact", 0, 128),
         ("table 1-bit, blocks of 256, less the mean row, turned, 4-bit state + exact", 0, 128)]
by_key = {(r["name"], r["rank"], r["candidates"]): r for r in results}
chosen = [full] + [by_key[k] for k in SHOWN if k in by_key]


def table(title, columns, value):
    print(f"\n## {title}\n")
    print("| candidate | " + " | ".join(columns) + " |")
    print("|---|" + "--:|" * len(columns))
    for r in chosen:
        print(f"| {label(r)} | " + " | ".join(f"{value(r, c):.1f}" for c in columns) + " |")


print("\nRows per kind (all / on the text):", ", ".join(f"{k} {full['groups'][k][0]}/{full['groups'][k][2]}" for k in kinds))
table("Same pick as the full table, per kind (%)", kinds, agree)
table("Same pick as the full table, per guess (%)", guesses + ["all"], agree)
table("Pick is the text's token, per kind (%), rows whose earlier guesses were the text's", kinds, lambda r, k: share(r, k, 3, 2))
table("Pick is the text's token, per guess (%)", guesses + ["all"], lambda r, k: share(r, k, 3, 2))

counts = sorted({r["candidates"] for r in results if r["candidates"]})
print("\n## Full pick among the candidates = agreement, by K (all rows / worst kind)\n")
print("| candidate | " + " | ".join(f"K{k}" for k in counts) + " |")
print("|---|" + "--:|" * len(counts))
seen = {}
for r in results:
    if r["candidates"]:
        seen.setdefault((r["name"], r["rank"]), {})[r["candidates"]] = r
for (name, rank), by in seen.items():
    cells = " | ".join(f"{agree(by[k], 'all'):.2f} / {min(agree(by[k], x) for x in kinds):.2f}" if k in by else "" for k in counts)
    print(f"| {name}{f' r{rank}' if rank else ''} | {cells} |")
