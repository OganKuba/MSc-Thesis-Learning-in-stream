"""NHTS features: ordering, imputation from warm-up rows only, code domains, ARFF columns."""
import numpy as np
import pandas as pd
import pytest

import config
from nhts import features as nh
from nhts import build_stream as nbs
from tests.conftest import parse_arff

RAW_COLS = ["trpmiles", "trvlcmin", "numontrp", "whytrp1s", "strttime", "tdaydate", "trptrans", "travday",
            "r_age", "worker", "driver", "educ", "hhsize", "hhvehcnt", "urbrur", "wrkcount", "edition_year"]


def _row(**kw):
    base = dict(trpmiles=10.0, trvlcmin=30.0, numontrp=1, whytrp1s=10, strttime=1745, tdaydate=202201,
                trptrans=1, travday=3, r_age=40, worker=1, driver=1, educ=4, hhsize=3, hhvehcnt=2,
                urbrur=1, wrkcount=1, edition_year=2022)
    base.update(kw)
    return base


def _df(rows):
    return pd.DataFrame(rows)[RAW_COLS]


def test_hand_computed_derived_values():
    """avg_speed = miles/(min/60); hour = strttime//100; age bins; EDUC 2022 recode; skip codes -> 0."""
    out = nh.add_features(_df([
        _row(tdaydate=202201),
        _row(tdaydate=202202, r_age=17, educ=8, worker=-1, driver=-1, trpmiles=5, trvlcmin=15, strttime=5),
        _row(tdaydate=202203, r_age=18, educ=3, trpmiles=1, trvlcmin=1000),
        _row(tdaydate=202204, r_age=35, educ=-1, trpmiles=500),
        _row(tdaydate=202205, r_age=55),
        _row(tdaydate=202206, r_age=65),
    ]))
    assert out["avg_speed"].iloc[0] == pytest.approx(20.0)
    assert out["avg_speed"].iloc[1] == pytest.approx(20.0)
    assert out["departure_hour"].tolist()[:2] == [17, 0]
    # EDUC 2022 recode: 4 -> 3, 8 -> 5, 3 -> 2, skip -1 -> 0
    assert out["education"].tolist() == [3, 5, 2, 0, 3, 3]
    assert out["worker"].tolist()[:2] == [1, 0] and out["driver"].tolist()[:2] == [1, 0]
    assert out["trip_distance"].iloc[3] == 200  # clipped at 200


def test_speed_clipped_and_zero_duration_imputed():
    """avg_speed <= 150 (1 mile in 1 min = 60 mph, 100 miles in 1 min -> 150); zero duration is imputed from warm-up."""
    out = nh.add_features(_df([
        _row(tdaydate=202201, trpmiles=100, trvlcmin=1),
        _row(tdaydate=202202, trpmiles=10, trvlcmin=30),
        _row(tdaydate=202203, trpmiles=10, trvlcmin=0),
    ]))
    assert out["avg_speed"].iloc[0] == 150
    assert out["avg_speed"].iloc[2] == pytest.approx(np.median([150.0, 20.0]))


def test_mode_target_per_edition_and_dropped_codes():
    """TRPTRANS is mapped per edition; unlisted codes drop the row."""
    out = nh.add_features(_df([
        _row(edition_year=2009, tdaydate=200901, trptrans=1),    # car
        _row(edition_year=2009, tdaydate=200902, trptrans=22),   # bicycle
        _row(edition_year=2017, tdaydate=201701, trptrans=1),    # walk
        _row(edition_year=2017, tdaydate=201702, trptrans=11),   # public bus
        _row(edition_year=2022, tdaydate=202201, trptrans=20),   # walk
        _row(edition_year=2022, tdaydate=202202, trptrans=5),    # not in 2022 map -> dropped
    ]))
    assert out["mode_target"].tolist() == ["PRIVATE_VEHICLE", "ACTIVE", "ACTIVE", "PUBLIC_TRANSIT", "ACTIVE"]


def test_order_is_edition_then_month_and_deterministic():
    """Rows sorted by edition then month regardless of input order; same input -> same order."""
    rows = [_row(edition_year=2022, tdaydate=202203, trpmiles=3), _row(edition_year=2009, tdaydate=200912, trpmiles=1),
            _row(edition_year=2022, tdaydate=202201, trpmiles=2), _row(edition_year=2017, tdaydate=201706, trpmiles=4)]
    out = nh.add_features(_df(rows))
    assert out["trip_distance"].tolist() == [1, 4, 2, 3]
    assert nh.add_features(_df(rows)).equals(out)


def test_edition_boundary_marks_first_row_of_new_edition():
    """edition_boundary is 1 exactly on the first row of 2017 and 2022, never on row 0."""
    out = nh.add_features(_df([
        _row(edition_year=2009, tdaydate=200901), _row(edition_year=2009, tdaydate=200902),
        _row(edition_year=2017, tdaydate=201701), _row(edition_year=2017, tdaydate=201702),
        _row(edition_year=2022, tdaydate=202201)]))
    assert out["edition_boundary"].tolist() == [0, 0, 1, 0, 1]


def _imputation_frame(late_vehicles, late_urban):
    rows = [_row(tdaydate=202201 + i, hhvehcnt=v, urbrur=u)
            for i, (v, u) in enumerate(zip([1, 2, 3, 10], [1, 2, 2, 2]))]
    rows += [_row(tdaydate=202201 + 4 + i, hhvehcnt=late_vehicles, urbrur=late_urban) for i in range(4)]
    rows += [_row(tdaydate=202210, hhvehcnt=-9, urbrur=-9)]
    return _df(rows)


def test_imputation_uses_only_first_rows(monkeypatch):
    """Missing values take median/mode of the first NHTS_IMPUTE_ROWS rows; later rows cannot influence them."""
    monkeypatch.setattr(config, "NHTS_IMPUTE_ROWS", 4)
    a = nh.add_features(_imputation_frame(late_vehicles=0, late_urban=2))
    b = nh.add_features(_imputation_frame(late_vehicles=18, late_urban=1))
    for out in (a, b):
        assert out["hh_vehicles"].iloc[-1] == pytest.approx(2.5)      # median(1,2,3,10)
        assert out["urban_rural"].iloc[-1] == 0                        # mode of urbrur==1 flags [1,0,0,0] -> 0
        assert out["urban_x_vehicles"].iloc[-1] == 0.0
    pd.testing.assert_frame_equal(a.iloc[:4], b.iloc[:4])


def test_no_lookahead_row_features_independent_of_later_rows(monkeypatch):
    """Changing rows after the imputation window leaves earlier rows' features unchanged."""
    monkeypatch.setattr(config, "NHTS_IMPUTE_ROWS", 4)
    base = _imputation_frame(0, 2)
    other = base.copy()
    other.loc[5:, ["trpmiles", "hhsize", "r_age", "trvlcmin"]] = [77, 9, 80, 5]
    a, b = nh.add_features(base), nh.add_features(other)
    pd.testing.assert_frame_equal(a.iloc[:5], b.iloc[:5])


def test_default_impute_window_is_warmup_length():
    """The imputation window equals the Java warm-up length of 1500 rows."""
    assert config.NHTS_IMPUTE_ROWS == 1500


def test_output_columns_and_arff_exclusions():
    """Features CSV keeps OUTPUT_COLS; ARFF-excluded columns are exactly edition_boundary/trip_duration/avg_speed."""
    assert set(nh.NOT_IN_ARFF) == {"edition_boundary", "trip_duration", "avg_speed"}
    assert set(nh.NOT_IN_ARFF) <= set(nh.OUTPUT_COLS)
    assert len([c for c in nh.OUTPUT_COLS if c not in nh.NOT_IN_ARFF and c != "mode_target"]) == 14
    assert set(nh.NOMINAL_FEATURES) == {"trip_purpose", "age_group", "worker", "driver", "education", "urban_rural"}


def test_stream_arff_columns_and_nominal_domains(tmp_path, monkeypatch):
    """ARFF: no excluded columns, nominal features have code lists, numeric ones NUMERIC, target last."""
    feats = nh.add_features(_df([
        _row(tdaydate=202201 + i, whytrp1s=w, r_age=a, trptrans=t)
        for i, (w, a, t) in enumerate([(1, 10, 1), (10, 40, 20), (97, 70, 8), (50, 30, 1)])]))
    csv, arff = tmp_path / "f.csv", tmp_path / "n.arff"
    feats.to_csv(csv, index=False)
    monkeypatch.setattr(config, "NHTS_FEATURES", csv)
    monkeypatch.setattr(config, "NHTS_ARFF", arff)
    nbs.build_stream()
    _, attrs, rows = parse_arff(arff)
    names = [a[0] for a in attrs]
    assert not set(names) & set(nh.NOT_IN_ARFF)
    assert names[-1] == "mode_target" and len(names) == 15
    types = dict(attrs)
    for c in nh.NOMINAL_FEATURES:
        assert types[c].startswith("{")
    for c in ["trip_distance", "num_persons", "departure_hour", "day_of_week", "hh_size", "hh_vehicles",
              "hh_workers", "urban_x_vehicles"]:
        assert types[c] == "NUMERIC"
    assert types["trip_purpose"] == "{1,2,6,9}"   # WHYTRP1S 1,10,50,97 -> categories 1,2,6,9
    assert types["age_group"] == "{0,1,2,4}"      # ages 10, 40, 70, 30 -> 0, 2, 4, 1
    assert len(rows) == 4
    assert all(r[names.index("worker")] in ("0", "1") for r in rows)
