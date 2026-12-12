"""Summarise ``steer_exit`` runs: does pushing along the outcome direction move the written code?

Per model and layer: mean change in logit P("0" | digit) against no push, for each α of the
probe ("fail") direction, with a bootstrap 95% CI over commands; the *slope* (change at +max α
minus change at −max α; negative = pushing toward "fail" lowers the success probability, as
expected) for the probe direction and for each random direction of the same norm; and the mean
P(digit) at ±max α (does the push break the format?).

    python3 mi_terminal/steer_summary.py results/mech/steer/<model> ... \\
        --out results/mech/steer/summary.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os

import numpy as np


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for run in args.runs:
        name = os.path.basename(run.rstrip("/"))
        rows = [json.loads(line) for line in open(os.path.join(run, "steer.jsonl"))]
        shift = collections.defaultdict(list)  # (layer, kind, alpha) -> per-command shift
        pdig = collections.defaultdict(list)
        for r in rows:
            zero = {x["layer"]: logit(x["p_zero_given_digit"]) for x in r["res"] if x["kind"] == "probe" and x["alpha"] == 0}
            for x in r["res"]:
                shift[(x["layer"], x["kind"], x["alpha"])].append(logit(x["p_zero_given_digit"]) - zero[x["layer"]])
                pdig[(x["layer"], x["kind"], x["alpha"])].append(x["p_digit"])
        for layer in sorted({k[0] for k in shift}):
            alphas = sorted(a for (L, k, a) in shift if L == layer and k == "probe")
            amax = max(alphas)
            n = len(shift[(layer, "probe", 0)])
            rec = {"model": name, "layer": layer, "commands": n,
                   "p_digit_0": round(float(np.mean(pdig[(layer, "probe", 0)])), 3)}
            for a in alphas:
                v = np.array(shift[(layer, "probe", a)])
                b = [v[rng.integers(0, n, n)].mean() for _ in range(1000)]
                rec[f"probe_{a:+g}"] = f"{v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
            slope = np.array(shift[(layer, "probe", amax)]) - np.array(shift[(layer, "probe", -amax)])
            b = [slope[rng.integers(0, n, n)].mean() for _ in range(1000)]
            rec["probe_slope"] = round(float(slope.mean()), 2)
            rec["probe_slope_ci"] = f"[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
            rand = sorted({k for (L, k, a) in shift if L == layer and k.startswith("random")})
            rs = [float(np.mean(np.array(shift[(layer, k, amax)]) - np.array(shift[(layer, k, -amax)]))) for k in rand]
            rec["random_slopes"] = " ".join(f"{x:+.2f}" for x in rs)
            rec["random_abs_max"] = round(max(abs(x) for x in rs), 2) if rs else None
            rec["p_digit_probe_pm"] = f"{np.mean(pdig[(layer, 'probe', -amax)]):.2f} / {np.mean(pdig[(layer, 'probe', amax)]):.2f}"
            out.append(rec)
            print(rec, flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
