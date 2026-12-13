"""ARFF writer: header types, quoting, missing values, ordering."""
import numpy as np
import pandas as pd

from common.arff import dataframe_to_arff, write_numeric_arff
from tests.conftest import parse_arff


def _frame():
    return pd.DataFrame({
        "num": [1.5, np.nan, 3.0],
        "cnt": [1, 2, 3],
        "txt": ["b", "a c", "a,b"],
        "flag": [True, False, True],
        "cat": pd.Categorical(["x", None, "y"]),
        "y": ["UP", "DOWN", "UP"],
    })


def test_header_types_and_target_last(tmp_path):
    """Strings/bools/categories/target nominal with sorted values, numbers NUMERIC, target last."""
    p = tmp_path / "a.arff"
    df = _frame()[["y", "num", "cnt", "txt", "flag", "cat"]]  # target deliberately first
    dataframe_to_arff(df, "rel", "y", p)
    rel, attrs, rows = parse_arff(p)
    assert rel == "rel"
    assert [a[0] for a in attrs] == ["num", "cnt", "txt", "flag", "cat", "y"]
    types = dict(attrs)
    assert types["num"] == "NUMERIC" and types["cnt"] == "NUMERIC"
    assert types["txt"] == "{'a c','a,b',b}"      # sorted: ' ' < ',' < 'b'
    assert types["flag"] == "{False,True}"
    assert types["cat"] == "{x,y}"
    assert types["y"] == "{DOWN,UP}"
    assert len(rows) == 3


def test_missing_values_and_data(tmp_path):
    """Missing numeric/nominal values are written as '?'; others keep their value."""
    p = tmp_path / "a.arff"
    dataframe_to_arff(_frame(), "rel", "y", p)
    _, _, rows = parse_arff(p)
    assert rows[0] == ["1.5", "1", "b", "True", "x", "UP"]
    assert rows[1] == ["?", "2", "a c", "False", "?", "DOWN"]
    assert rows[2] == ["3", "3", "a,b", "True", "y", "UP"]


def test_quoting_special_characters(tmp_path):
    """Names/values with space, comma, quote, percent, braces, @ or backslash are quoted and escaped."""
    p = tmp_path / "q.arff"
    df = pd.DataFrame({"my col": [1.0, 2.0], "t": ["it's", "50%"], "y": ["{a}", "@b"]})
    dataframe_to_arff(df, "rel", "y", p)
    text = p.read_text()
    assert "@ATTRIBUTE 'my col' NUMERIC" in text
    assert "@ATTRIBUTE t {'50%','it\\'s'}" in text
    assert "@ATTRIBUTE y {'@b','{a}'}" in text
    _, attrs, rows = parse_arff(p)
    assert attrs[0][0] == "my col"
    assert rows[0][1:] == ["it's", "{a}"]
    assert rows[1][1:] == ["50%", "@b"]


def test_integral_float_nominal_has_no_decimal_point(tmp_path):
    """Integral float category codes are written as '1' in header and data alike."""
    p = tmp_path / "n.arff"
    df = pd.DataFrame({"c": pd.Series(["1.0", "2.0"]).astype(float).astype(object), "y": ["a", "b"]})
    dataframe_to_arff(df, "rel", "y", p)
    _, attrs, rows = parse_arff(p)
    assert dict(attrs)["c"] == "{1,2}"
    assert [r[0] for r in rows] == ["1", "2"]


def test_missing_target_raises(tmp_path):
    """A target column absent from the frame is an error."""
    import pytest
    with pytest.raises(ValueError):
        dataframe_to_arff(pd.DataFrame({"a": [1]}), "r", "y", tmp_path / "x.arff")


def test_numeric_arff_drops_nan_rows_and_keeps_target_last(tmp_path):
    """write_numeric_arff: all NUMERIC, rows with NaN in any column (incl. target) dropped, target last."""
    p = tmp_path / "r.arff"
    df = pd.DataFrame({"t": [10.0, 20.0, 30.0, np.nan], "a": [1.0, np.nan, 3.0, 4.0], "b": [0.1, 0.2, 0.3, 0.4]})
    write_numeric_arff(df, "t", "reg", p)
    _, attrs, rows = parse_arff(p)
    assert attrs == [("a", "NUMERIC"), ("b", "NUMERIC"), ("t", "NUMERIC")]
    assert [[float(x) for x in r] for r in rows] == [[1.0, 0.1, 10.0], [3.0, 0.3, 30.0]]
    assert "?" not in p.read_text().split("@DATA")[1]
