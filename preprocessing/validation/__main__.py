"""Validate the generated stream data. Usage (from preprocessing/):

    python -m validation                 # files at the paths in config.py
    python -m validation --data-dir DIR  # same file names inside DIR (e.g. a scratch rebuild)
    python -m validation --quick         # skip the slow NYC leak test

Writes validation/report.md and exits with 1 if any check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import config
from validation import nhts, nyc, yahoo
from validation.core import Paths, Report

STREAM_CONFIGS = config.ROOT.parent / "stream" / "src" / "main" / "java" / "thesis" / "experiments"
# Rows per time step of the real streams; label_batch / persistence_lag in the experiment configs must match.
ENTITIES_PER_STEP = {"NYCTaxi": nyc.N_ZONES, "YahooFinance": yahoo.N_TICKERS}
ARFF_FOR = {"NYCTaxi": ("NYC_ARFF", "NYC_REG_ARFF"), "YahooFinance": ("YAHOO_ARFF", "YAHOO_REG_ARFF"),
            "NHTS": ("NHTS_ARFF",)}


def check_experiment_configs(report: Report) -> None:
    """Real-data entries in the Java configs point at our ARFFs and use the right delayed-label step."""
    for name in ("master_experiments_adaptive.json", "master_experiments_regression.json"):
        cfg = json.loads((STREAM_CONFIGS / name).read_text(encoding="utf-8"))
        datasets = [d for b in cfg.get("blocks", [cfg]) for d in b.get("datasets", []) if d.get("type") == "arff"]
        for d in datasets:
            expected_files = {Path(getattr(config, a)).name for a in ARFF_FOR[d["name"]]}
            report.add("experiment configs", f"{name}: {d['name']} reads a preprocessing ARFF",
                       Path(d["path"]).name in expected_files, d["path"])
            step = ENTITIES_PER_STEP.get(d["name"], 1)
            keys = ["label_batch"] + (["persistence_lag"] if "regression" not in name else [])
            got = {k: d.get(k, 1) for k in keys}
            report.add("experiment configs", f"{name}: {d['name']} {'/'.join(keys)} = {step}",
                       all(v == step for v in got.values()), f"{got}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", help="directory holding the generated CSV/ARFF files (default: config paths)")
    parser.add_argument("--quick", action="store_true", help="skip the NYC perturbation leak test")
    args = parser.parse_args()

    paths, report = Paths(args.data_dir), Report()
    for title, step in (("Experiment configs", lambda: check_experiment_configs(report)),
                        ("Yahoo Finance", lambda: yahoo.run(report, paths)),
                        ("NYC Taxi", lambda: nyc.run(report, paths, quick=args.quick)),
                        ("NHTS", lambda: nhts.run(report, paths))):
        print(f"== {title}")
        try:
            step()
        except Exception as exc:  # a broken or outdated file must fail the report, not stop it
            report.add(title, "checks ran to completion", False, f"{type(exc).__name__}: {exc}")

    out = Path(__file__).resolve().parent / "report.md"
    report.write_markdown(out, args.data_dir or "config paths")
    print(f"\n{len(report.results) - len(report.failed)}/{len(report.results)} checks passed -> {out}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
