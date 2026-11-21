import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.common import aggregate
from analysis.experiments import cross
from analysis.plots import bars, timeseries


def test_alarms_per_run_global_only_and_zero_runs():
    """Expected by hand: seed 1 has 2 global (+1 local ignored), seed 2 has none -> mean 1.0, not 2.0."""
    al = pd.DataFrame({"dataset": "D", "variant": "A", "seed": [1, 1, 1],
                       "global_alarm": [1, 1, 0]})
    runs = pd.DataFrame({"dataset": "D", "variant": "A", "seed": [1, 2]})
    assert aggregate.alarms_per_run(al, runs).alarm_count.iloc[0] == pytest.approx(1.0)
    assert aggregate.alarms_per_run(al).alarm_count.iloc[0] == pytest.approx(2.0)


def test_alarm_delta_global_only():
    """Expected: the local alarm row is dropped, delta = after - before."""
    al = pd.DataFrame({"dataset": "D", "variant": "A", "seed": 1, "global_alarm": [1, 0],
                       "window_accuracy_before": [0.5, 0.5], "window_accuracy_after": [0.7, 0.9]})
    out = aggregate.alarm_delta(al)
    assert len(out) == 1 and out.delta_acc.iloc[0] == pytest.approx(0.2)


def test_bar_cells_match_missing_cell_by_x_centre():
    """Expected: with (ds2, B) missing, B's bar over ds3 is still attributed to ds3."""
    df = pd.DataFrame({"dataset": ["d1", "d1", "d2", "d3", "d3"],
                       "variant": ["A", "B", "A", "A", "B"], "v": 1.0})
    datasets, variants = ["d1", "d2", "d3"], ["A", "B"]
    df["dataset"] = pd.Categorical(df.dataset, categories=datasets, ordered=True)
    df["variant"] = pd.Categorical(df.variant, categories=variants, ordered=True)
    fig, ax = plt.subplots()
    sns.barplot(data=df, x="dataset", y="v", hue="variant", ax=ax, errorbar=None)
    cells = {(v, d) for _, v, d in bars.bar_cells(ax, datasets, variants)
             if _.get_height() > 0}
    plt.close(fig)
    assert cells == {("A", "d1"), ("B", "d1"), ("A", "d2"), ("A", "d3"), ("B", "d3")}


def test_n_features_from_importance_not_selection():
    """Expected: 25 features from importance rows although only 0..9 are ever selected."""
    imp = pd.DataFrame({"dataset": "D", "feature_index": [0, 24]})
    sel = pd.DataFrame({"selected_features": ["0|1|9"]})
    assert timeseries.n_features("D", imp, sel) == 25
    assert timeseries.n_features("D", None, sel) == 10


def test_scatter_rows_same_datasets():
    """Expected: x NaN on d2 for B drops d2 for every variant; d1 stays."""
    s = pd.DataFrame({"dataset": ["d1", "d2", "d1", "d2"], "variant": ["A", "A", "B", "B"],
                      "kappa_mean": [0.5, 0.9, 0.4, 0.8], "x": [1.0, 2.0, 3.0, np.nan]})
    out = bars.scatter_rows(s, "x")
    assert set(out.dataset) == {"d1"} and len(out) == 2


def test_cross_dedupe_and_common_scope():
    """Expected: duplicate (dataset, variant) counted once; variant C lacking d2 is left out."""
    m = pd.DataFrame({"block": ["E1", "E2", "E1", "E1", "E1"],
                      "dataset": ["d1", "d1", "d2", "d1", "d2"],
                      "variant": ["A", "A", "A", "C", "B"], "kappa_mean": [0.5, 0.5, 0.7, 0.1, 0.2]})
    d = cross.dedupe_runs(m)
    assert len(d) == 4
    scope, ds = cross.common_scope(d, {"d1", "d2"})
    assert ds == ["d1", "d2"] and set(scope.variant) == {"A"}
