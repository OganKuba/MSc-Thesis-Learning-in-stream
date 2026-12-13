"""NHTS: per-edition mode mapping, value domains, cross-edition consistency, no ordering artefacts."""
import numpy as np
import pandas as pd

import config
from nhts import features as hf, load as hl
from validation.core import Paths, Report, check_arff

DATASET = "NHTS"
CLASSES = ["ACTIVE", "PRIVATE_VEHICLE", "PUBLIC_TRANSIT"]
CLASS_SHARE_RANGE = {"ACTIVE": (0.03, 0.20), "PUBLIC_TRANSIT": (0.005, 0.08), "PRIVATE_VEHICLE": (0.75, 0.95)}
DOMAINS = {
    "worker": {0, 1}, "driver": {0, 1}, "urban_rural": {0, 1},
    "education": set(range(0, 6)), "trip_purpose": set(range(1, 10)),
    "age_group": set(range(0, 5)), "day_of_week": set(range(1, 8)), "departure_hour": set(range(0, 24)),
}
MAX_EDITION_SHIFT = 0.10  # max change of one category share between consecutive editions
ORDER_WINDOW = 1000  # = evaluation window size


def _max_adjacent_shift(shares: pd.DataFrame) -> float:
    """Largest change of a category share between consecutive editions (rows = editions)."""
    return float(shares.diff().abs().max().max())


def _mode_map_checks(report: Report) -> None:
    for ed in config.NHTS_EDITIONS:
        classes = config.NHTS_MODE_CLASSES[ed]
        codes = [c for cs in classes.values() for c in cs]
        report.add(DATASET, f"{ed}: each TRPTRANS code mapped to one class", len(codes) == len(set(codes)))
        path = hl._find(config.NHTS_RAW / str(ed), hl.FILE_NAMES[ed]["trip"])
        col = next(c for c in pd.read_csv(path, nrows=0).columns if c.lower() == "trptrans")
        present = set(pd.to_numeric(pd.read_csv(path, usecols=[col])[col], errors="coerce").dropna().astype(int))
        unused = sorted(set(codes) - present)
        report.add(DATASET, f"{ed}: every mapped TRPTRANS code occurs in the raw trip file", not unused, f"unused: {unused}")


def run(report: Report, paths: Paths) -> None:
    _mode_map_checks(report)
    feats = pd.read_csv(paths("NHTS_FEATURES"), low_memory=False)
    n_features = len(hf.OUTPUT_COLS) - len(hf.NOT_IN_ARFF) - 1  # minus the target
    check_arff(report, DATASET, paths("NHTS_ARFF"), n_features, "mode_target", CLASSES, expected_rows=len(feats))

    edition = feats["edition_boundary"].cumsum().map(dict(enumerate(config.NHTS_EDITIONS)))
    report.add(DATASET, "editions in order 2009 -> 2017 -> 2022", feats["edition_boundary"].sum() == 2
               and edition.notna().all(), f"rows per edition: {edition.value_counts().sort_index().to_dict()}")

    bad = {c: sorted(set(feats[c].dropna().astype(int)) - d) for c, d in DOMAINS.items()}
    bad = {c: v for c, v in bad.items() if v}
    report.add(DATASET, "categorical features within their code domains", not bad, f"{bad}")

    shares = pd.crosstab(edition, feats["mode_target"], normalize="index")
    out = [f"{ed}:{cls}" for ed in shares.index for cls, (lo, hi) in CLASS_SHARE_RANGE.items()
           if not lo <= shares.loc[ed, cls] <= hi]
    report.add(DATASET, "class shares plausible in every edition", not out,
               "; ".join(f"{ed}: " + ", ".join(f"{c[:6]} {v:.1%}" for c, v in shares.loc[ed].items()) for ed in shares.index))

    speed = feats.groupby([edition, "mode_target"])["avg_speed"].median().unstack()
    order_ok = ((speed["ACTIVE"] < speed["PUBLIC_TRANSIT"]) & (speed["PUBLIC_TRANSIT"] < speed["PRIVATE_VEHICLE"])).all()
    report.add(DATASET, "median speed ACTIVE < PUBLIC_TRANSIT < PRIVATE in every edition", order_ok,
               "; ".join(f"{ed}: " + "/".join(f"{v:.1f}" for v in speed.loc[ed]) for ed in speed.index))

    kids = feats["age_group"] == 0
    driver, worker = (feats.loc[kids, "driver"] == 1).mean(), (feats.loc[kids, "worker"] == 1).mean()
    report.add(DATASET, "children (0-17) rarely drivers/workers (skip code handled)", driver < 0.25 and worker < 0.15,
               f"driver {driver:.1%}, worker {worker:.1%}")

    # Coding errors show up as a jump at an edition boundary; gradual trends across 13 years are real.
    shift_p = _max_adjacent_shift(pd.crosstab(edition, feats["trip_purpose"], normalize="index"))
    report.add(DATASET, f"trip_purpose: no jump between consecutive editions (max shift < {MAX_EDITION_SHIFT:.0%})",
               shift_p < MAX_EDITION_SHIFT, f"max shift {shift_p:.1%}")
    answered = feats["education"] > 0
    shift_e = _max_adjacent_shift(pd.crosstab(edition[answered], feats.loc[answered, "education"], normalize="index"))
    report.add(DATASET, f"education: no jump between consecutive editions (max shift < {MAX_EDITION_SHIFT:.0%})",
               shift_e < MAX_EDITION_SHIFT, f"max shift {shift_e:.1%}")

    # Sorting by month + start time made every month a 00:00-23:59 sweep (std of the rolling mean ~4 h).
    rolling_hour = feats["departure_hour"].rolling(ORDER_WINDOW).mean().dropna()
    report.add(DATASET, f"no time-of-day ordering artefact (std of {ORDER_WINDOW}-row mean departure hour < 1 h)",
               rolling_hour.std() < 1.0, f"std {rolling_hour.std():.2f} h")
