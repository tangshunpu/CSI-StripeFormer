"""Evaluate one checkpoint or check all published test results on the supplied splits."""

import argparse
import csv
import math
from itertools import groupby
from pathlib import Path

from dataset.cost2100 import load_test
from utils import GROUP_SIZE, device_for_run, evaluate, load_model

ROOT = Path(__file__).resolve().parent


def score_text(scores):
    return (f"NMSE={scores.nmse_db:.6f} dB  rho={scores.rho:.6f}  "
            f"global={scores.global_db:.6f} dB")


def reproduce(folders, device, batch_size):
    with (ROOT / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    failures = []
    checked = 0
    for (version, scenario), group in groupby(rows, key=lambda r: (r["test_set"], r["scenario"])):
        if folders[version] is None:
            continue
        x, hf = load_test(folders[version], scenario)
        if len(x) != 20_000:
            raise ValueError(f"Expected 20,000 test samples, found {len(x)}")
        for row in group:
            model, info = load_model(ROOT / row["checkpoint"], device)
            cr = int(row["cr"])
            if (info["scenario"], info["cr"], info["epoch"]) != (scenario, cr, int(row["epoch"])):
                raise ValueError(f"Wrong checkpoint for {row['checkpoint']}")
            scores = evaluate(model, x, device, hf, batch_size)
            name = f"{version} {scenario} 1/{cr} {row['protocol']}"
            delta = scores.nmse_db - float(row["nmse_db"])
            ok = abs(delta) <= 0.01 and math.isclose(scores.rho, float(row["rho"]), abs_tol=0.0001)
            print(f"{name:<35} {score_text(scores)}  delta={delta:+.6f} dB", flush=True)
            if not ok:
                failures.append(name)
            checked += 1
    if failures:
        raise SystemExit("Outside tolerance for " + ", ".join(failures))
    print(f"Verified {checked} test results against results.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="Check original Indoor and Outdoor")
    parser.add_argument("--fixed", type=Path, help="Check corrected Outdoor, zero-shot and FT100")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate this model on --data")
    parser.add_argument("--data", type=Path, help="Directory containing the test MAT files")
    parser.add_argument("--batch-size", type=int, default=GROUP_SIZE, help="Inference batch size")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= GROUP_SIZE:
        parser.error(f"--batch-size must be between 1 and {GROUP_SIZE}")
    if args.original or args.fixed:
        if args.data or args.checkpoint:
            parser.error("Use --original/--fixed separately from --data and --checkpoint")
        reproduce({"original": args.original, "fixed": args.fixed}, device_for_run(), args.batch_size)
    elif args.checkpoint and args.data:
        device = device_for_run()
        model, info = load_model(args.checkpoint, device)
        x, hf = load_test(args.data, info["scenario"])
        scores = evaluate(model, x, device, hf, args.batch_size)
        print(f"{args.checkpoint}  n={len(x)}  {score_text(scores)}")
    else:
        parser.error("Provide --original and/or --fixed, or use --checkpoint with --data")


if __name__ == "__main__":
    main()
