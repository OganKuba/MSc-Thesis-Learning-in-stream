"""NYC Taxi: zone set and neighbours, complete hourly grid, causal features (incl. a perturbation leak test)."""
import numpy as np
import pandas as pd

import build_regression_arff
import config
from nyc_taxi import features as nf
from validation.core import Paths, Report, check_arff

DATASET = "NYCTaxi"
N_ZONES = 20
PROBE_HOUR = pd.Timestamp("2023-06-15 17:00")  # hour perturbed in the leak test


def _zone_checks(report: Report) -> None:
    zones, neighbors = config.NYC_ZONES, config.ZONE_NEIGHBORS
    report.add(DATASET, f"zones.json: {N_ZONES} distinct zones", len(set(zones)) == N_ZONES, f"{zones}")
    report.add(DATASET, "zones.json: every zone has neighbours", all(neighbors.get(z) for z in zones))
    selected = set(zones)
    asym = [(a, b) for a in zones for b in neighbors[a] if b in selected and a not in neighbors[b]]
    report.add(DATASET, "zones.json: adjacency symmetric among selected zones", not asym, f"{asym[:5]}")


def _leak_test(report: Report, paths: Paths) -> None:
    """Changing demand and trip stats in hour t must not change any feature of hour t."""
    agg = pd.read_csv(paths("NYC_AGGREGATED"), parse_dates=["timestamp"])
    base = nf.add_features(agg)
    pert = agg.copy()
    hit = pert["timestamp"] == PROBE_HOUR
    pert.loc[hit, "trip_count"] = pert.loc[hit, "trip_count"] * 5 + 100
    for c in nf._AVG_COLS:
        pert.loc[hit, c] = pert.loc[hit, c] * 7 + 50
    alt = nf.add_features(pert)
    cols = [c for c in base.columns if c not in ("timestamp", "zone_id", "trip_count", "demand_level")]
    b = base[base["timestamp"] == PROBE_HOUR].set_index("zone_id")[cols]
    a = alt[alt["timestamp"] == PROBE_HOUR].set_index("zone_id")[cols]
    changed = [c for c in cols if not np.allclose(a[c], b[c])]
    report.add(DATASET, f"leak test: perturbing hour {PROBE_HOUR} changes none of its features",
               len(b) == N_ZONES and not changed, f"changed: {changed}" if changed else "")


def run(report: Report, paths: Paths, quick: bool = False) -> None:
    _zone_checks(report)
    feats = pd.read_csv(paths("NYC_FEATURES"), parse_dates=["timestamp"])
    n = len(feats)

    check_arff(report, DATASET, paths("NYC_ARFF"), len(nf._FEATURE_COLS), "demand_level", ["HIGH", "LOW"],
               expected_rows=n)

    report.add(DATASET, "stream zones = zones.json", set(feats["zone_id"]) == set(config.NYC_ZONES))
    per_hour = feats.groupby("timestamp")["zone_id"].nunique()
    report.add(DATASET, f"every hour has all {N_ZONES} zones (one time step = {N_ZONES} rows)",
               (per_hour == N_ZONES).all() and n % N_ZONES == 0, f"{len(per_hour):,} hours, {n:,} rows")
    report.add(DATASET, "rows ordered by hour, then zone",
               feats["timestamp"].is_monotonic_increasing
               and feats.groupby("timestamp")["zone_id"].apply(lambda s: s.is_monotonic_increasing).all())

    by_zone = feats.sort_values(["zone_id", "timestamp"])
    gaps = by_zone.groupby("zone_id")["timestamp"].diff().dropna().dt.total_seconds() / 3600
    n_years = len(config.NYC_YEARS)
    report.add(DATASET, "hourly grid without gaps (only the spring DST hour is missing)",
               set(gaps.unique()) <= {1.0, 2.0} and (gaps == 2).sum() == N_ZONES * n_years,
               f"largest gap {gaps.max():.0f} h, 2-hour gaps: {int((gaps == 2).sum())} (expected {N_ZONES * n_years})")

    g = by_zone.groupby("zone_id")["trip_count"]
    prev = g.shift(1)
    report.add(DATASET, "trip_count_lag1 equals the previous hour (causal lags)",
               np.allclose(by_zone["trip_count_lag1"][prev.notna()], prev.dropna()))
    roll4 = g.transform(lambda s: s.shift(1).rolling(4).mean())
    report.add(DATASET, "rolling_mean_4h = mean of the 4 previous hours",
               np.allclose(by_zone["rolling_mean_4h"][roll4.notna()], roll4.dropna()))

    days = feats["timestamp"].dt.normalize()
    holidays = nf._MajorUSHolidays().holidays(start=days.min(), end=days.max())
    report.add(DATASET, "is_holiday matches the holiday calendar",
               (feats["is_holiday"].astype(bool) == days.isin(holidays)).all(),
               f"{days[feats['is_holiday'] == 1].nunique()} holiday days")

    high = feats.groupby("zone_id")["demand_level"].apply(lambda s: (s == "HIGH").mean())
    report.add(DATASET, "HIGH share per zone between 35% and 65%", high.between(0.35, 0.65).all(),
               f"{high.min():.1%} - {high.max():.1%}")

    reg = check_arff(report, DATASET, paths("NYC_REG_ARFF"), len(build_regression_arff.NYC_REG_FEATURES),
                     "trip_count", None, expected_rows=n)
    if reg is not None:
        expected = feats.sort_values(["timestamp", "zone_id"])["trip_count"].to_numpy()
        report.add(DATASET, "regression target = trip_count of the same row", np.allclose(reg["trip_count"], expected))

    if quick:
        report.add(DATASET, "leak test (skipped with --quick)", True, "skipped")
    else:
        _leak_test(report, paths)
