import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from analysis.tables import hypothesis as H
from analysis.tables.hypothesis import Test


def ref_holm(p):
    """Textbook step-down Holm (Holm 1979), written independently."""
    p = np.asarray(p, float)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok], kind="stable")]
    m = len(order)
    out = np.full(len(p), np.nan)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        out[idx] = run
    return out


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_reference_random(seed):
    """Expected: hand-written step-down Holm on random vectors."""
    p = np.random.default_rng(seed).uniform(0, 0.2, 7)
    np.testing.assert_allclose(H.holm(p.tolist()), ref_holm(p))


def test_holm_nan_and_ties():
    """Expected: Holm by hand; m counts only finite p, NaN stays NaN, ties share step."""
    p = [0.01, np.nan, 0.01, 0.04, 0.5]
    got = np.array(H.holm(p))
    # m=4 sorted: .01,.01,.04,.5 -> 4*.01=.04, 3*.01=.03->.04, 2*.04=.08, 1*.5=.5
    np.testing.assert_allclose(got[[0, 2, 3, 4]], [0.04, 0.04, 0.08, 0.5])
    assert np.isnan(got[1])


def test_holm_caps_at_one_and_empty():
    """Expected: adjusted p never exceeds 1; empty list gives empty."""
    assert H.holm([0.6, 0.7]) == [1.0, 1.0]
    assert H.holm([]) == []


def test_holm_example_known():
    """Expected: classic example p=(.01,.04,.03,.005): sorted .005*4,.01*3,.03*2,.04*1 -> .02,.03,.06,.06."""
    np.testing.assert_allclose(H.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_rank_biserial_all_positive_negative():
    """Expected: r = +1 / -1 when all differences share a sign."""
    assert H.rank_biserial(np.array([1.0, 2, 3])) == 1.0
    assert H.rank_biserial(np.array([-1.0, -2, -3])) == -1.0


def test_rank_biserial_mixed_with_tied_magnitudes():
    """Expected by hand: |d|=1,1,2,3 -> ranks 1.5,1.5,3,4; T+=1.5+3=4.5? d=[1,-1,2,-3]: T+=1.5+3=4.5, T-=1.5+4=5.5, r=-0.1."""
    assert H.rank_biserial(np.array([1.0, -1, 2, -3])) == pytest.approx(-0.1)


def test_rank_biserial_zeros_and_nan_dropped():
    """Expected by hand: zeros/NaN removed; d=[2,-1] ranks 2,1 -> (2-1)/3."""
    assert H.rank_biserial(np.array([0.0, 2, np.nan, -1])) == pytest.approx(1 / 3)
    assert np.isnan(H.rank_biserial(np.array([0.0, 0.0])))


def test_rank_biserial_sign_flip_symmetry():
    """Expected: r(-d) = -r(d)."""
    d = np.random.default_rng(1).normal(size=15)
    assert H.rank_biserial(-d) == pytest.approx(-H.rank_biserial(d))


def test_paired_test_matches_scipy():
    """Expected: scipy.stats.wilcoxon on the non-zero differences, two-sided."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=12) + 0.5
    b = rng.normal(size=12)
    a[0] = b[0]  # a zero difference
    d = a - b
    res = H.paired_test(a, b)
    assert res["p"] == pytest.approx(sps.wilcoxon(d[d != 0]).pvalue)
    assert res["n"] == 12
    assert res["median_delta"] == pytest.approx(np.median(d))


def test_paired_test_counts_only_finite_pairs():
    """Expected: n = number of pairs where both are finite; median over those."""
    a = np.array([1.0, 2, np.nan, 4, 5, 6])
    b = np.array([0.0, 0, 1, np.nan, 1, 1])
    res = H.paired_test(a, b)
    assert res["n"] == 4
    assert res["median_delta"] == pytest.approx(np.median([1, 2, 4, 5]))


def test_paired_test_all_equal_gives_nan_p():
    """Expected: no non-zero differences -> p undefined (NaN), median 0."""
    res = H.paired_test(np.ones(4), np.ones(4))
    assert np.isnan(res["p"]) and res["median_delta"] == 0 and res["n"] == 4


def test_wtl_direction_and_format():
    """Expected by hand: higher-is-better counts positive deltas as wins; LOWER_IS_BETTER flips."""
    d = pd.Series({"a": 0.1, "b": 0.0, "c": -0.2, "d": 1e-12, "e": np.nan})
    assert H.wtl(d, "kappa") == "1/2/1"
    assert H.wtl(d, "recovery_max_drop") == "1/2/1"
    d2 = pd.Series({"a": 0.1, "b": 0.3, "c": -0.2})
    assert H.wtl(d2, "kappa") == "2/0/1"
    assert H.wtl(d2, "detection_delay") == "1/0/2"


def _per_run(rows):
    return pd.DataFrame(rows, columns=["dataset", "variant", "seed", "kappa"])


def test_pair_synthetic_keeps_seeds_real_collapses():
    """Expected by hand: SEA keeps 2 seed rows; NHTS seeds mean into one row (0.6 vs 0.2)."""
    pr = _per_run([
        ("SEA", "A", 1, 0.5), ("SEA", "A", 2, 0.6), ("SEA", "B", 1, 0.4), ("SEA", "B", 2, 0.3),
        ("NHTS", "A", 1, 0.5), ("NHTS", "A", 2, 0.7), ("NHTS", "B", 1, 0.1), ("NHTS", "B", 2, 0.3),
    ])
    p = H._pair(pr, Test("h", "A", "B"), "kappa")
    assert len(p[p.dataset == "SEA"]) == 2
    n = p[p.dataset == "NHTS"]
    assert len(n) == 1
    assert n.kappa_a.iloc[0] == pytest.approx(0.6) and n.kappa_b.iloc[0] == pytest.approx(0.2)


def test_pair_respects_dataset_subset_and_drops_nan():
    """Expected: only listed datasets, NaN pairs removed, unmatched seeds dropped."""
    pr = _per_run([
        ("SEA", "A", 1, 0.5), ("SEA", "B", 1, 0.4), ("SEA", "A", 2, np.nan), ("SEA", "B", 2, 0.4),
        ("SEA", "A", 3, 0.9),
        ("RBF", "A", 1, 0.5), ("RBF", "B", 1, 0.4),
    ])
    p = H._pair(pr, Test("h", "A", "B", datasets=("SEA",)), "kappa")
    assert list(p.dataset) == ["SEA"] and list(p.seed) == [1]
    assert H._pair(pr, Test("h", "A", "B"), "missing").empty


def test_run_family_holm_only_over_holm_tests_per_metric():
    """Expected: Holm hand-computed over the 2 holm tests; descriptive keeps NaN; wtl 'W/T/L'."""
    rows = []
    rng = np.random.default_rng(0)
    for ds in ["S1", "S2"]:
        for s in range(1, 7):
            base = rng.uniform(0.5, 0.6)
            rows += [(ds, "A", s, base + 0.05 + s * 0.001), (ds, "B", s, base),
                     (ds, "C", s, base + 0.0005 * s * (-1) ** s)]
    pr = _per_run(rows)
    tests = [Test("h1", "A", "B"), Test("h2", "C", "B"), Test("h3", "A", "C", holm=False)]
    res = H.run_family(pr, tests, ["kappa"])
    ps = res.p.values
    exp = ref_holm([ps[0], ps[1]])
    np.testing.assert_allclose(res.p_holm.values[:2], exp)
    assert np.isnan(res.p_holm.values[2])
    assert res.wtl.iloc[0] == "2/0/0"
    assert res.wtl.str.fullmatch(r"\d+/\d+/\d+").all()
    # p itself equals scipy on the paired diffs
    d = np.array([r[3] for r in rows if r[1] == "A"]) - np.array([r[3] for r in rows if r[1] == "B"])
    assert ps[0] == pytest.approx(sps.wilcoxon(d).pvalue)


def test_run_family_holm_is_separate_per_metric():
    """Expected: with a metric missing for test 2, Holm for that metric uses m=1 (finite only)."""
    pr = pd.DataFrame({"dataset": ["S"] * 8, "variant": ["A"] * 4 + ["B"] * 4, "seed": [1, 2, 3, 4] * 2,
                       "kappa": [.9, .8, .7, .95, .1, .2, .3, .05],
                       "recovery_max_drop": [.1, .2, .3, .4, .2, .3, .5, .9]})
    res = H.run_family(pr, [Test("h", "A", "B")], ["kappa", "recovery_max_drop"])
    for _, r in res.iterrows():
        assert r.p_holm == pytest.approx(r.p)  # m=1 per metric
    assert res[res.metric == "recovery_max_drop"].wtl.iloc[0] == "1/0/0"


def test_run_family_groups_column():
    """Expected: wtl_<group> counts only datasets in the group."""
    pr = _per_run([("S", "A", 1, .5), ("S", "B", 1, .4), ("NHTS", "A", 1, .1), ("NHTS", "B", 1, .4)])
    res = H.run_family(pr, [Test("h", "A", "B")], ["kappa"], groups={"real": {"NHTS"}, "syn": {"S"}})
    assert res.wtl.iloc[0] == "1/0/1"
    assert res.wtl_real.iloc[0] == "0/0/1" and res.wtl_syn.iloc[0] == "1/0/0"


# ---- Friedman ----

def _fr_frame(mat, variants, metric="kappa"):
    rows = [(f"D{i}", v, 1, mat[i][j]) for i in range(len(mat)) for j, v in enumerate(variants)]
    return pd.DataFrame(rows, columns=["dataset", "variant", "seed", metric])


def _iman(chi2, n, k):
    f = (n - 1) * chi2 / (n * (k - 1) - chi2)
    return f, sps.f.sf(f, k - 1, (k - 1) * (n - 1))


@pytest.mark.parametrize("mat", [
    [[.9, .5, .1], [.8, .6, .2], [.7, .65, .3], [.95, .4, .35], [.85, .45, .05], [.75, .55, .15]],
    [[.9, .9, .1], [.8, .6, .6], [.7, .7, .7], [.95, .4, .35], [.85, .85, .05], [.75, .55, .55]],
])
def test_friedman_matches_scipy(mat):
    """Expected: friedmanchisquare chi2 (tie-corrected) and Iman-Davenport F from scipy.f."""
    mat = np.array(mat)
    v = ["A", "B", "C"]
    res = H.friedman_family(_fr_frame(mat, v), v)
    chi2, _ = sps.friedmanchisquare(*mat.T)
    f, p = _iman(chi2, *mat.shape)
    assert res["chi2"] == pytest.approx(chi2)
    assert res["F"] == pytest.approx(f)
    assert res["p"] == pytest.approx(p)
    assert (res["k"], res["N"]) == (3, 6)


def test_friedman_direction_higher_better():
    """Expected by hand: highest kappa gets rank 1 (A: rank 1 on all rows)."""
    mat = np.array([[.9, .5, .1], [.8, .6, .2], [.7, .65, .3]])
    res = H.friedman_family(_fr_frame(mat, ["A", "B", "C"]), ["A", "B", "C"])
    assert res["avg_ranks"].to_dict() == {"A": 1.0, "B": 2.0, "C": 3.0}


def test_friedman_direction_lower_better_recovery_max_drop():
    """Expected by hand: for recovery_max_drop smallest value is rank 1."""
    mat = np.array([[.9, .5, .1], [.8, .6, .2], [.7, .65, .3]])
    res = H.friedman_family(_fr_frame(mat, ["A", "B", "C"], "recovery_max_drop"), ["A", "B", "C"],
                            "recovery_max_drop")
    assert res["avg_ranks"].to_dict() == {"A": 3.0, "B": 2.0, "C": 1.0}


def test_friedman_averages_seeds_and_drops_incomplete_datasets():
    """Expected: per-dataset seed means; dataset lacking a variant excluded (N=3)."""
    mat = np.array([[.9, .5, .1], [.8, .6, .2], [.7, .65, .3]])
    df = _fr_frame(mat, ["A", "B", "C"])
    extra = pd.DataFrame([("D9", "A", 1, .5), ("D9", "B", 1, .4)], columns=df.columns)
    dup = df[df.dataset == "D0"].assign(seed=2, kappa=lambda x: x.kappa)  # same values -> same mean
    res = H.friedman_family(pd.concat([df, extra, dup]), ["A", "B", "C"])
    assert res["N"] == 3
    assert res["mean"]["A"] == pytest.approx(np.mean([.9, .8, .7]))


def test_friedman_too_few_returns_none():
    """Expected: N<2 or k<2 gives None."""
    df = _fr_frame(np.array([[.9, .5, .1]]), ["A", "B", "C"])
    assert H.friedman_family(df, ["A", "B", "C"]) is None
    df = _fr_frame(np.array([[.9, .5], [.8, .6]]), ["A", "B"])
    assert H.friedman_family(df, ["A"]) is None


# ---- per_run_metrics ----

def _windows():
    rows = []
    # run (E1, SEA, A, 1): 3 windows of 100, last has 50 rows -> excluded
    for i, (s, e, kt) in enumerate([(0, 99, 0.2), (100, 199, 0.4), (200, 249, 0.9)]):
        rows.append(("E1", "SEA", "A", 1, s, e, kt))
    # STAGGER run, full windows only
    rows += [("E1", "STAGGER", "A", 1, 0, 99, 0.5), ("E1", "STAGGER", "A", 1, 100, 199, 0.7)]
    return pd.DataFrame(rows, columns=["block", "dataset", "variant", "seed", "start_instance",
                                       "end_instance", "kappa_temporal"])


def test_per_run_metrics_saturated_nan_and_kt_excludes_short_window(monkeypatch):
    """Expected by hand: STAGGER kappa NaN; SEA kappa_temporal=(0.2+0.4)/2 (short window dropped); drop mean."""
    raw = pd.DataFrame({"block": ["E1", "E1", "E1", "E2"], "dataset": ["SEA", "STAGGER", "SEA", "SEA"],
                        "variant": ["A", "A", "B", "A"], "seed": [1, 1, 1, 1],
                        "status": ["OK", "OK", "FAIL", "OK"], "kappa": [0.8, 0.99, 0.1, 0.3]})
    rec = pd.DataFrame({"dataset": ["SEA", "SEA"], "variant": ["A", "A"], "seed": [1, 1],
                        "max_drop": [0.1, 0.3]})
    monkeypatch.setattr(H, "_runs_raw", lambda: raw)
    monkeypatch.setitem(H.config.SATURATED_DATASETS_BY_BLOCK, "E1", {"STAGGER"})
    out = H.per_run_metrics("E1", {"windows": _windows(), "recovery_time": rec}).set_index("dataset")
    assert len(out) == 2  # FAIL and other block rows excluded
    assert np.isnan(out.loc["STAGGER", "kappa"])
    assert out.loc["SEA", "kappa"] == pytest.approx(0.8)
    assert out.loc["SEA", "kappa_temporal"] == pytest.approx(0.3)
    assert out.loc["STAGGER", "kappa_temporal"] == pytest.approx(0.6)
    assert out.loc["SEA", "recovery_max_drop"] == pytest.approx(0.2)
    assert np.isnan(out.loc["STAGGER", "recovery_max_drop"])


def test_per_run_metrics_no_runs_raw(monkeypatch):
    """Expected: missing runs_raw gives empty frame with key columns."""
    monkeypatch.setattr(H, "_runs_raw", lambda: None)
    assert list(H.per_run_metrics("E1", {}).columns) == ["dataset", "variant", "seed"]
