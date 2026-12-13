"""Shared fixtures; makes the preprocessing/ directory importable."""
import sys
from pathlib import Path

import pytest

PREP = Path(__file__).resolve().parents[1]
if str(PREP) not in sys.path:
    sys.path.insert(0, str(PREP))


@pytest.fixture
def nyc_zones(monkeypatch):
    """Tiny zone setup: stream zones 1,2; zone 3 is only a neighbour."""
    import config
    monkeypatch.setattr(config, "NYC_ZONES", [1, 2])
    monkeypatch.setattr(config, "ZONE_NEIGHBORS", {1: [2, 3], 2: [1, 3]})
    monkeypatch.setattr(config, "NYC_DEMAND_ZONES", [1, 2, 3])


def parse_arff(path):
    """Minimal ARFF parser -> (relation, [(name, type_str)], rows as list of str lists)."""
    import csv
    attrs, rows, in_data, relation = [], [], False, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            low = line.lower()
            if in_data:
                rows.append(next(csv.reader([line], quotechar="'", escapechar="\\")))
            elif low.startswith("@relation"):
                relation = line.split(None, 1)[1]
            elif low.startswith("@attribute"):
                body = line.split(None, 1)[1]
                if body.startswith("'"):
                    end = 1
                    while not (body[end] == "'" and body[end - 1] != "\\"):
                        end += 1
                    name, typ = body[1:end].replace("\\'", "'"), body[end + 1:].strip()
                else:
                    name, typ = body.split(None, 1)
                attrs.append((name, typ))
            elif low.startswith("@data"):
                in_data = True
    return relation, attrs, rows


def read_header(path):
    """Header-only parse: (attrs list of (name, type_str)); stops at @DATA."""
    attrs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.lower().startswith("@attribute"):
                name, typ = line.split(None, 1)[1].rstrip("\n").split(None, 1)
                attrs.append((name, typ))
            elif line.lower().startswith("@data"):
                break
    return attrs
