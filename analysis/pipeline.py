"""Regenerate every thesis table and figure from the experiment CSVs."""
from __future__ import annotations

import shutil
import time
import warnings

from . import config, loaders
from .experiments import cross, cumulative, e1, e2, e3, e4, e5, e6_regression, mean_windowed_kappa

GENERATED_SUFFIXES = {".pdf", ".png", ".svg", ".tex"}

STEPS = [e1, e2, e3, e4, e5, cross, cumulative, mean_windowed_kappa, e6_regression]


def clean_outputs() -> int:
    """Delete previously generated figures/tables and empty subdirectories."""
    removed = 0
    for root in (config.FIGURES_DIR, config.TABLES_DIR):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_file() and path.suffix.lower() in GENERATED_SUFFIXES:
                path.unlink()
                removed += 1
            elif path.is_dir() and not any(path.iterdir()):
                shutil.rmtree(path, ignore_errors=True)
    return removed


def main():
    warnings.filterwarnings("default")
    t0 = time.time()
    print(">>> Thesis results pipeline starting")
    print(f">>> Cleaned {clean_outputs()} stale figure/table artefact(s)")
    loaders.data_inventory()
    for step in STEPS:
        step.run()
    print(f"\n>>> Done in {time.time() - t0:.1f}s")
