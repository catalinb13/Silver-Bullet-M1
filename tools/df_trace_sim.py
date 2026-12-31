#!/usr/bin/env python3
"""Offline DFlash2 trace analyser and Dinkelbach draft-depth controller simulator.

Reads JSONL round traces written by `STRATA_DFLASH_TRACE_JSONL=<file>` (one record per
verification round) and reports:

  * the measured verify / draft cost curves by row count,
  * the softmax confidence calibration exponent against observed acceptances,
  * predicted throughput for fixed draft depths vs a Dinkelbach (renewal-reward) controller
    that picks the depth per round from DFlash2 slot confidences and the fitted cost curve,
  * the per-round depth chosen by the controller and its online rate.

No third-party dependencies.  Usage:
    python3 tools/df_trace_sim.py /tmp/df_trace_code_b2.jsonl /tmp/df_trace_code_b4.jsonl ...

The throughput figures are model estimates (expected tokens from reported slot scores,
median measured round costs); they are meant to rank policies on the same trace before
running live A/B tests, not as a promise of wall-clock speedup.
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict


def load_rounds(paths):
    rounds = []
    plain = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec["_file"] = path
                if rec.get("event") == "plain":
                    plain.append(rec)
                elif rec.get("event") == "round":
                    rounds.append(rec)
    return rounds, plain


def softmax(xs, temp=1.0):
    if not xs:
        return []
    m = max(xs)
    ws = [math.exp((x - m) / max(temp, 1e-6)) for x in xs]
    s = sum(ws)
    return [w / s for w in ws]


def slot_probs(rec):
    """Best-effort proposal probability of each drafted token, per slot."""
    out = []
    draft = rec.get("draft", [])
    slots = rec.get("slots", [])
    for i, tok in enumerate(draft):
        if i < len(slots) and slots[i].get("cands"):
            cands = slots[i]["cands"]
            scores = [float(c[1]) for c in cands]
            probs = softmax(scores)
            chosen = int(slots[i].get("chosen", tok))
            p = 0.0
            for c, q in zip(cands, probs):
                if int(c[0]) == chosen:
                    p += q
            # If the chosen token is not in the recorded candidate list, fall back to 1/(len+1).
            out.append(p if p > 0 else 1.0 / (len(cands) + 1))
        else:
            # Suffix / copy proposals are deterministic; treat them as confident.
            out.append(0.999 if rec.get("source") in ("suffix", "copy") else 1.0 / (len(draft) + 1))
    return out


def fit_line(xs, ys):
    n = len(xs)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (ys[0], 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return (my, 0.0)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return (my - slope * mx, slope)


def build_cost_model(rounds):
    by_rows = defaultdict(list)
    by_draft = defaultdict(list)
    for r in rounds:
        rows = int(r.get("rows", len(r.get("draft", [])) + 1))
        by_rows[rows].append(float(r.get("verify_ms", 0.0)))
        k = len(r.get("draft", []))
        if k:
            by_draft[k].append(float(r.get("draft_ms", 0.0)))
    rows_sorted = sorted(by_rows)
    verify_med = {rows: statistics.median(by_rows[rows]) for rows in rows_sorted}
    draft_med = {k: statistics.median(by_draft[k]) for k in sorted(by_draft)}
    # Linear fit of verify cost vs rows (used to interpolate unseen widths and plain rows=1).
    vx = [rows for rows in rows_sorted for _ in by_rows[rows]]
    vy = [v for rows in rows_sorted for v in by_rows[rows]]
    v0, v1 = fit_line(vx, vy)
    dx = [k for k in sorted(draft_med)]
    dy = [draft_med[k] for k in dx]
    d0, d1 = fit_line(dx, dy)
    overhead = statistics.median([
        float(r.get("rollback_ms", 0.0)) + float(r.get("commit_ms", 0.0))
        for r in rounds
    ] or [0.0])
    plain_ms = statistics.median([
        float(r.get("ms", 0.0)) for r in rounds if r.get("event") == "plain"
    ] or [0.0])

    def verify_ms(rows):
        if rows in verify_med:
            return verify_med[rows]
        return max(0.0, v0 + v1 * rows)

    def draft_ms(k):
        if k == 0:
            return 0.0
        if k in draft_med:
            return draft_med[k]
        return max(0.0, d0 + d1 * k)

    return {
        "verify_med": verify_med, "draft_med": draft_med,
        "verify_fit": (v0, v1), "draft_fit": (d0, d1),
        "overhead": overhead, "plain_ms": plain_ms,
        "verify_ms": verify_ms, "draft_ms": draft_ms,
    }


def calibrate_sharpness(rounds):
    """Fit p_eff = p^sharp to observed accepted prefix length via grid search."""
    best_s, best_ll = 1.0, -1e18
    for si in range(4, 401):
        sharp = si / 100.0
        ll = 0.0
        n = 0
        for r in rounds:
            probs = [min(1.0, max(0.0, p)) for p in slot_probs(r)]
            matched = int(r.get("matched", 0))
            for i in range(min(len(probs), matched)):
                ll += math.log(max(1e-6, probs[i] ** sharp))
                n += 1
            if matched < len(probs):
                p = probs[matched]
                # Rejection at this slot; do not over-penalise deterministic suffix nodes.
                if r.get("source") == "dflash":
                    ll += math.log(max(1e-6, 1.0 - p ** sharp))
                    n += 1
        if n:
            score = ll / n
            if score > best_ll:
                best_ll, best_s = score, sharp
    return best_s


def expected_tokens(probs, k, sharp):
    """Linearity-of-expectation accepted tokens for a linear chain of k drafts (+1 bonus/anchor)."""
    exp = 1.0
    cum = 1.0
    for i in range(min(k, len(probs))):
        p = min(1.0, max(1e-6, probs[i]))
        cum *= p ** sharp
        exp += cum
    return exp


def simulate(rounds, model, sharp, min_k=1, max_k=7):
    """Compare fixed depths and Dinkelbach depth selection on rounds with >= max_k slots."""
    eligible = [r for r in rounds if len(r.get("draft", [])) >= min_k and r.get("source") == "dflash"]
    if not eligible:
        return None
    # Only use rounds whose draft length covers the candidate depth; for fixed k use available prefix.
    all_round = eligible

    def cost(k):
        return model["draft_ms"](k) + model["verify_ms"](k + 1) + model["overhead"]

    def fixed(k):
        toks = 0.0
        ms = 0.0
        for r in all_round:
            probs = slot_probs(r)
            if len(probs) < k:
                # pad missing slots with the last available probability
                probs = probs + [probs[-1] if probs else 0.5] * (k - len(probs))
            toks += expected_tokens(probs, k, sharp)
            ms += cost(k)
        return toks / max(ms, 1e-9) * 1e3

    # Dinkelbach renewal-reward controller (inferrax style): maintain running rate R,
    # choose k maximizing E[tokens(k)] - R * cost(k). Start at plain-rate estimate.
    plain_ms = model["plain_ms"] or model["verify_ms"](1)
    rate = 1.0 / max(plain_ms, 1e-6)  # tok/ms
    chosen = []
    ema_alpha = 0.12
    tok_sum = ms_sum = 0.0
    for idx, r in enumerate(all_round):
        probs = slot_probs(r)
        max_avail = min(max_k, len(probs))
        best_k, best_val = min_k, -1e18
        # Cap opportunity cost by this round's best instantaneous rate (avoids collapse
        # under a stale high EMA, as in inferrax's DepthModel).
        best_inst = 0.0
        for k in range(min_k, max_avail + 1):
            e = expected_tokens(probs, k, sharp)
            best_inst = max(best_inst, e / cost(k))
        r_use = min(rate, best_inst)
        for k in range(min_k, max_avail + 1):
            e = expected_tokens(probs, k, sharp)
            val = e - r_use * cost(k)
            if val > best_val:
                best_val, best_k = val, k
        k = best_k
        chosen.append(k)
        e = expected_tokens(probs, k, sharp)
        c = cost(k)
        tok_sum += e
        ms_sum += c
        # Update rate EMA from the predicted outcome (offline analogue of observe_round).
        inst = e / c
        if idx < 6:
            rate = inst
        else:
            rate = (1 - ema_alpha) * rate + ema_alpha * inst
    return {
        "rounds": len(all_round),
        "fixed": {k: fixed(k) for k in range(min_k, max_k + 1)},
        "controller_tps": tok_sum / max(ms_sum, 1e-9) * 1e3,
        "depth_hist": {k: chosen.count(k) for k in sorted(set(chosen))},
        "mean_chosen": sum(chosen) / len(chosen),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--max-k", type=int, default=7)
    args = ap.parse_args(argv)
    rounds, plain = load_rounds(args.traces)
    if not rounds:
        print("no round records found", file=sys.stderr)
        return 2
    model = build_cost_model(rounds)
    sharp = calibrate_sharpness(rounds)
    v0, v1 = model["verify_fit"]
    d0, d1 = model["draft_fit"]
    print(f"rounds={len(rounds)} plain_events={len(plain)}")
    print(f"verify ms by rows: " + ", ".join(f"{r}:{v:.1f}" for r, v in sorted(model["verify_med"].items())))
    print(f"draft  ms by k   : " + ", ".join(f"{k}:{v:.1f}" for k, v in sorted(model["draft_med"].items())))
    print(f"verify fit: {v0:.2f} + {v1:.2f}*rows ms; draft fit: {d0:.2f} + {d1:.2f}*k ms; "
          f"rollback+commit {model['overhead']:.2f} ms")
    print(f"calibrated confidence exponent sharp={sharp:.2f}")
    sim = simulate(rounds, model, sharp, max_k=args.max_k)
    if sim:
        print(f"estimated fixed-depth tok/s: "
              + ", ".join(f"k={k}:{v:.1f}" for k, v in sim["fixed"].items()))
        print(f"estimated Dinkelbach controller tok/s: {sim['controller_tps']:.1f} "
              f"(mean depth {sim['mean_chosen']:.2f}, hist {sim['depth_hist']})")
    # Observed acceptance summary for calibration sanity.
    asc = [int(r.get("accepted", 1)) for r in rounds]
    print(f"observed accepted tok/round: mean={sum(asc)/len(asc):.2f} max={max(asc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
