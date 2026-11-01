# Data validation

Reproducible checks of the generated stream data (CSV + ARFF) and of the experiment configs that read it.

```bash
cd preprocessing
.venv/bin/python -m run_all       # build CSV/ARFF from the raw files
.venv/bin/python -m validation    # validate them -> validation/report.md, exit code 1 on any failure
```

Options: `--data-dir DIR` validates files with the same names inside `DIR` (e.g. a scratch rebuild);
`--quick` skips the NYC perturbation leak test (~10 s).

## Files
- `core.py` — result/report classes, ARFF reader, generic ARFF checks.
- `yahoo.py`, `nyc.py`, `nhts.py` — dataset-specific checks.
- `__main__.py` — CLI; also checks the Java experiment configs.
- `report.md` — report of the last run.
- `report_before_fixes.md` — the same checks on the data generated before the preprocessing fixes (19 failures).

## What is checked
**Every ARFF:** file exists; expected number of features, target last; unique attribute names; row count matches
the features CSV; no missing values; all numeric values finite; nominal values within the header; no constant
feature; target classes and their shares.

**Experiment configs:** real-data entries point at these ARFFs; `label_batch` / `persistence_lag` equal the
number of entities per time step (NYC 20 zones, Yahoo 80 tickers, NHTS 1).

| Dataset | Checks |
|---|---|
| Yahoo | every day has all 80 tickers; rows ordered by date and ticker; return lags equal the previous day's return; target recomputed from the raw adjusted close (0 mismatches); features comparable across tickers (IQR spread < 20x); class shares 20–50%; regression target = next day's return of the same ticker |
| NYC | 20 zones from `zones.json`, each with neighbours, adjacency symmetric; every hour has all 20 zones; complete hourly grid (only the spring DST hour missing); `trip_count_lag1` and `rolling_mean_4h` recomputed from previous hours; `is_holiday` matches the holiday calendar; HIGH share per zone 35–65%; regression target; **leak test**: perturbing demand and trip statistics in one hour changes none of that hour's features |
| NHTS | every TRPTRANS code mapped to exactly one class and present in the raw files; editions in order; categorical features within their code domains; class shares plausible per edition; median speed ACTIVE < PUBLIC_TRANSIT < PRIVATE in every edition; children rarely drivers/workers (skip code); no jump in trip purpose or education shares between consecutive editions (coding errors); no time-of-day ordering artefact |

Thresholds are module constants at the top of each file.
