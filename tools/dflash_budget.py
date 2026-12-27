#!/usr/bin/env python3
"""Read STRATA_DFLASH_PROF=1 output from stdin and budget single-stream decode."""
import argparse
import re
import sys

PROFILE = re.compile(
    r"dflash2: (\d+) rounds, .*?accepted (\d+)/(\d+) drafts, .*?blk=(\d+), "
    r".*?total=([\d.]+)ms"
)


def report(lines, target):
    count = 0
    for line in lines:
        match = PROFILE.search(line)
        if not match:
            continue
        rounds, accepted, drafted, block = map(int, match.groups()[:4])
        total_ms = float(match[5])
        if not rounds or total_ms <= 0 or not 0 <= accepted <= drafted <= rounds * (block - 1):
            raise ValueError(f"invalid profile: {line.strip()}")
        count += 1
        credited = rounds + accepted
        print(f"blk={block} rounds={rounds} tokens/round={credited/rounds:.2f} "
              f"ms/round={total_ms/rounds:.2f} credited_tok/s={1000*credited/total_ms:.2f} "
              f"required_tokens/round={target*total_ms/(1000*rounds):.2f} "
              f"budget_ms/round={1000*credited/(target*rounds):.2f} "
              f"full_block_tok/s={1000*block*rounds/total_ms:.2f}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=80)
    args = parser.parse_args()
    if not 0 < args.target < float("inf"):
        parser.error("--target must be finite and positive")
    if not report(sys.stdin, args.target):
        parser.error("no DFlash2 profiles found")
