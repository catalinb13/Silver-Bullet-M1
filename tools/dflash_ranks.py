#!/usr/bin/env python3
"""Summarize greedy STRATA_DFLASH_RANKS=1 stderr, counting only verified prefixes."""
import re
import sys
from collections import Counter

ROW = re.compile(r"df_rank pos=(\d+) raw=(\d+) ids=\[([\d, ]+)\]")
TARGET = re.compile(r"df_target matched=(\d+) correction=(\d+)")


def summarize(lines):
    rows = []
    counts = Counter()
    for line in lines:
        if match := ROW.search(line):
            pos, raw, ids = match.groups()
            if int(pos) != len(rows):
                raise ValueError("missing or interleaved candidate rows")
            rows.append((int(raw), list(map(int, ids.split(",")))))
        if match := TARGET.search(line):
            matched, correction = map(int, match.groups())
            if not rows or matched > len(rows):
                raise ValueError("missing selector rows; use greedy sampling with selector enabled")
            counts["rounds"] += 1
            counts["accepted"] += matched
            # The target after a rejected token is conditioned on a wrong prefix.
            for pos, (raw, ids) in enumerate(rows[:matched + 1]):
                counts["tested"] += 1
                want = ids[0] if pos < matched else correction
                counts["raw_hits"] += raw == want
                if pos == matched:
                    rank = ids.index(want) + 1 if want in ids else None
                    bucket = ("absent" if rank is None else "second" if rank == 2
                              else "third_fourth" if rank <= 4 else "fifth_plus")
                    counts[bucket] += 1
                    counts["misses"] += 1
                    counts["first_slot_misses"] += pos == 0
            rows.clear()
    if rows or not counts["rounds"]:
        raise ValueError("incomplete or empty greedy rank trace")
    return counts


if __name__ == "__main__":
    stats = summarize(sys.stdin)
    for name in ("rounds", "tested", "accepted", "raw_hits", "misses", "first_slot_misses",
                 "second", "third_fourth", "fifth_plus", "absent"):
        print(f"{name}={stats[name]}", end=" ")
    print()
