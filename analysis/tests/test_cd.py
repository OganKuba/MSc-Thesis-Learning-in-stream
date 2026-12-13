import numpy as np
import pytest

from analysis.tables import cd

# Demsar (2006), JMLR 7, Table 5: Nemenyi q_0.05 for k = 2..10.
DEMSAR_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


@pytest.mark.parametrize("k", range(2, 11))
@pytest.mark.parametrize("n", [5, 14, 30])
def test_cd_matches_demsar_table5(k, n):
    """Expected: Demsar 2006 Table 5 q_0.05 * sqrt(k(k+1)/(6N))."""
    exp = DEMSAR_Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    assert cd.critical_difference(k, n) == pytest.approx(exp, abs=1e-3 * np.sqrt(k * (k + 1) / (6 * n)) + 1e-9)


def test_cd_demsar_worked_example():
    """Expected: Demsar's example k=4, N=14 gives CD = 2.569*sqrt(20/84) = 1.254."""
    assert cd.critical_difference(4, 14) == pytest.approx(1.254, abs=2e-3)


def test_cd_alpha_10_demsar():
    """Expected: Demsar Table 5 q_0.10 for k=3 is 2.052."""
    assert cd.critical_difference(3, 6, alpha=0.10) == pytest.approx(2.052 * np.sqrt(12 / 36), abs=1e-3)


def test_cd_scales_with_n():
    """Expected: CD proportional to 1/sqrt(N)."""
    assert cd.critical_difference(5, 40) == pytest.approx(cd.critical_difference(5, 10) / 2)


def test_cliques_examples():
    """Expected by hand: ranks 1,1.5,2.2,4 with CD 1.5 -> spans <1.5: (0,1) [1.5-1=.5], (1,2)[.7], (0,2)? 2.2-1=1.2<1.5 -> (0,2) only."""
    assert cd._cliques(np.array([1.0, 1.5, 2.2, 4.0]), 1.5) == [(0, 2)]


def test_cliques_overlapping_and_separate():
    """Expected by hand: ranks 1,2,3,4 CD 1.5 -> (0,1),(1,2),(2,3) overlapping maximal runs."""
    assert cd._cliques(np.array([1.0, 2, 3, 4]), 1.5) == [(0, 1), (1, 2), (2, 3)]
    assert cd._cliques(np.array([1.0, 1.2, 5.0, 5.1]), 1.0) == [(0, 1), (2, 3)]


def test_cliques_none_and_strict_boundary():
    """Expected: span must be strictly below CD; no pair -> empty."""
    assert cd._cliques(np.array([1.0, 3.0, 5.0]), 1.0) == []
    assert cd._cliques(np.array([1.0, 2.0]), 1.0) == []
