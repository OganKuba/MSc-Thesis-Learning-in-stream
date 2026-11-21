"""Steps shared by the per-block experiment modules."""
from __future__ import annotations

import pandas as pd

from .. import config, loaders
from ..tables import cd, hypothesis


def load_block_or_skip(block: str) -> dict | None:
    """Block data, or None (after a message) when its summary is missing."""
    data = loaders.load_block(block)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print(f"  {block} summary missing, skipping")
        return None
    return data


def write_rankings(block: str, per_run: pd.DataFrame):
    """Friedman tables and critical-difference diagrams per model family."""
    families = config.FAMILIES_BY_BLOCK[block]
    hypothesis.write_friedman_tables(block, per_run, families)
    cd.write_cd_diagrams(block, per_run, families)
