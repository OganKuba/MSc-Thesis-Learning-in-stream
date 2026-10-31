"""Appendix tables: whole-stream cumulative kappa and accuracy per block."""
from __future__ import annotations

from .. import config, loaders
from ..common import latex, ordering

# Block -> (caption description, results section label).
BLOCK_LABELS = {
    "E1": ("baseline", "sec:results-e1"),
    "E2": ("E2 adaptive-selection", "sec:results-e2"),
    "E3": ("E3 ablation", "sec:results-e3"),
    "E4": ("E4 Low/HiDyn", "sec:results-e4"),
    "E5": ("E5 detector-comparison", "sec:results-e5"),
}


def _write(block: str, summary, metric: str, name: str, caption: str):
    pv = ordering.metric_pivot(block, summary, metric, index="dataset", columns="variant")
    latex.write_df_table(name, pv, caption=caption, label=f"tab:{name[4:]}")


def run():
    for block in config.BLOCKS:
        summary = loaders.load_block(block).get("summary")
        if summary is None or len(summary) == 0:
            print(f"  [cumulative-appendix] {block}: no summary, skipping")
            continue
        desc, sec_label = BLOCK_LABELS[block]
        prefix = f"tab_{block.lower()}_cumulative"
        _write(block, summary, "kappa_cumulative_mean", f"{prefix}_kappa",
               rf"{block} {desc}: whole-stream cumulative Cohen's $\kappa$ per "
               r"(dataset, variant), accumulated over every post-warmup instance with no "
               r"eviction (as opposed to the final-window $\kappa$ used as the primary "
               rf"metric in Section~\ref{{{sec_label}}}). Bold = best per row.")
        _write(block, summary, "accuracy_cumulative_mean", f"{prefix}_accuracy",
               rf"{block} {desc}: whole-stream cumulative accuracy per "
               r"(dataset, variant), accumulated over every post-warmup instance with no "
               r"eviction. Bold = best per row.")
        print(f"  [cumulative-appendix] {block}: wrote cumulative kappa/accuracy tables")
