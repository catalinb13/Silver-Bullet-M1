#!/usr/bin/env python3
"""Analyze one NemoChonk Q3_K_XL prefill route trace and optional verifier replay."""
import argparse
import re
import statistics
from collections import defaultdict

# Decimal GB from the local GGUF tensor offsets. Excludes token embeddings,
# selector codebooks and routed experts. The draft also reads the target head.
TARGET = 3.739049888
DRAFT = 0.837555200 + 0.553648128


def report(lines, bandwidth):
    layers = {}
    timings = defaultdict(list)
    for line in lines:
        if m := re.search(r'nemo_routes layer=(\d+) nt=(\d+) k=(\d+) bytes=(\d+) ids=\[([\d, ]+)\]', line):
            layer, nt, k, size = map(int, m.groups()[:4])
            ids = list(map(int, m[5].split(',')))
            if layer in layers or len(ids) != nt * k or k != 10 or any(i >= 512 for i in ids):
                raise ValueError('expected one complete top-10 prefill chunk')
            layers[layer] = (size, [set(ids[i:i+k]) for i in range(0, len(ids), k)])
        if m := re.search(r'nemo_verify pos=\d+ width=(\d+) ms=([\d.]+)', line):
            timings[int(m[1])].append(float(m[2]))
    if len(layers) != 28 or any(len(rows) != nt or any(len(x) != 10 for x in rows) for _, rows in layers.values()):
        raise ValueError('expected exactly 28 complete MoE layers for one prompt')
    single = sum(size * 10 for size, _ in layers.values()) / 1e9
    for width in [1, 2, 4, 8, 16]:
        if width > nt:
            break
        unique = sum(size * statistics.mean(len(set.union(*rows[i:i+width]))
                     for i in range(nt-width+1)) for size, rows in layers.values()) / 1e9
        total = TARGET + unique + (DRAFT if width > 1 else 0)
        print(f'width={width} expert_GB={unique:.3f} repeated={1-unique/(width*single):.1%} '
              f'weight_GB={total:.3f} ideal_ms={1000*total/bandwidth:.2f} '
              f'needed_tokens_at_80={80*total/bandwidth:.2f}', end='')
        if times := timings.get(width):
            ms = statistics.mean(times)
            print(f' samples={len(times)} verify_ms={ms:.2f} free_perfect_draft_tps={1000*width/ms:.1f}', end='')
        print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=argparse.FileType('r'))
    parser.add_argument('--bandwidth', type=float, default=302, help='assumed GB/s')
    args = parser.parse_args()
    if not 0 < args.bandwidth < float('inf'):
        parser.error('bandwidth must be finite and positive')
    report((line for f in args.logs for line in f), args.bandwidth)
