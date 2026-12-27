#!/usr/bin/env python3
"""Measure perfect re-ranking of the draft shortlists at observed greedy anchors."""
import sys
from dflash_ranks import ROW, TARGET


def coverage(lines):
    rounds, rows, future = [], [], []
    for line in lines:
        if m := ROW.search(line):
            if int(m[1]) != len(rows):
                raise ValueError('incomplete or interleaved selector trace')
            rows.append(list(map(int, m[3].split(','))))
        if m := TARGET.search(line):
            hits, correction = map(int, m.groups())
            if not rows or hits > len(rows):
                raise ValueError('missing selector rows')
            rounds.append((len(future), rows, hits))
            future.extend(row[0] for row in rows[:hits])
            future.append(correction)
            rows = []
    if not rounds or rows:
        raise ValueError('empty or incomplete trace')
    length = max(len(r) for _, r, _ in rounds)
    # The successor shortlist is fixed before scoring against the predecessor.
    # After the first miss only membership, not the original ranking, is usable.
    complete = [(i, r, h) for i, r, h in rounds if len(r) == length and i+length <= len(future)]
    if not complete:
        raise ValueError('no complete windows')
    def prefix(i, r):
        return next((j for j, ids in enumerate(r) if future[i+j] not in ids), len(r))
    n = len(complete)
    return (length+1, n, 1+sum(h for _, _, h in complete)/n,
            1+sum(prefix(i,r) for i,r,_ in complete)/n)


if __name__ == '__main__':
    width, count, actual, oracle = coverage(sys.stdin)
    print(f'width={width} windows={count} actual={actual:.3f} perfect_shortlist={oracle:.3f}')
