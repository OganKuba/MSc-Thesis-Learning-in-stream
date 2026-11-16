# stream — drift-aware feature selection experiments (Java 17, MOA 2024.07)

Prequential experiments E1–E5 (classification) and E6 (regression) of the thesis.
Inputs are the ARFF files produced by `../preprocessing`; outputs go to `results/`
(E1–E5) and `results_regression/` (E6) and are read by `../analysis`.

## Layout (`src/main/java/thesis`)

| Package | Contents |
|---|---|
| `experiments` | `UnifiedStreamExperimentRunner` (E1–E5: thread pool), `RunPlan` (run expansion and sharing), `RunWorker` (one run, `runPrequentialLoop()`), `RegressionExperimentRunner` (E6), JSON configs |
| `experiments.config` | `ExperimentConfig` — snake_case JSON bound by Jackson; unknown keys are rejected |
| `experiments.factory` | `ComponentFactory` — streams, selectors, detectors, models from a config variant |
| `experiments.output` | `ResultCsvWriter`, `RunDetailedRecorder` (per-instance logs, recovery), `BlockStatisticalAnalysis` (Friedman, Nemenyi, Wilcoxon, CD diagrams), `RunResult` |
| `stream` | `SyntheticStreamFactory` — SEA, STAGGER, Hyperplane, RandomRBF, LED, custom feature drift, noise features |
| `detection` | `TwoLevelDriftDetector`: Level 1 ADWIN / HDDM_A / HDDM_W / DDM, Level 2 `PerFeatureKSWIN` + BH-FDR |
| `discretization` | `PiDDiscretizer` (TV-PiD: equal-width Layer 1, class-aware Layer 2) |
| `selection` | `FeatureSelector`; S1 `StaticFeatureSelector`, S2 `AlarmTriggeredSelector`, S3 `PeriodicSelector`, S4 `DriftAwareSelector`, `NoFeatureSelection`; shared bases `AbstractRankingSelector`, `AbstractSwapSelector` |
| `selection.ranking` | `InformationGainRanker`, `AdaptiveFeatureCount` (G-test + BH-FDR feature count) |
| `models` | `ModelWrapper`, `FeatureSpace`, `FilteredHeaderBuilder`, `ModelSize` |
| `models.baseline` | `HoeffdingTreeWrapper`, `ARFWrapper`, `SRPWrapper` (on the selector's subset), majority / no-change |
| `models.driftaware` | `NativeDriftAwareSRP` (DA-SRP), `DAARFWrapper` (DA-ARF), shared `DriftAwareEnsemble`, `FeatureImportance` |
| `evaluation.metrics` | `MetricsCollector`, Cohen / cumulative / temporal kappa, RAM-Hours |
| `evaluation.stats` | Friedman, Nemenyi, Wilcoxon, CD-diagram export |

Smoke tests (plain `main` classes) live in `src/test/java`.

## Requirements

- JDK 17 (the scripts default to `~/.jdks/temurin-17.0.19`; override with `JAVA_HOME`)
- Maven, only to fetch dependencies into `~/.m2`:

```bash
mvn dependency:resolve
mvn dependency:get -Dartifact=com.github.fracpete:sizeofag:1.1.0   # model-size agent for RAM-Hours
```

## Run

```bash
cd stream
bash run_smoke_tests.sh                 # compiles main + test, runs all smoke tests
bash run_experiments.sh                 # E1-E5, config master_experiments_adaptive.json -> results/
bash run_regression.sh                  # E6, config master_experiments_regression.json -> results_regression/
bash run_experiments.sh path/to/other.json
```

`run_experiments.sh` overwrites the CSVs in `results/`. Then build figures and tables
from the repository root with `analysis/.venv/bin/python -m analysis`.

## Configs (`src/main/java/thesis/experiments/`)

- `master_experiments_adaptive.json` — the thesis configuration: 5 seeds, 12 threads,
  warm-up 1500, window 1000, blocks E1–E5; S1–S4 choose the feature count by G-test + BH (`count_fdr_q`).
- `master_experiments_regression.json` — E6.

Real datasets are referenced by absolute ARFF paths; on a new machine replace the
`/home/kubog/MSc-Thesis-Learning-in-stream` prefix with the local clone path.
Missing ARFF files are skipped (`skip_missing_arff`).

Per-dataset protocol keys (default 1 = plain test-then-train, previous-row NoChange):
- `label_batch` — rows per time step; all rows of a step are predicted before any of their labels
  is used for training, detection or selection (delayed labels). NYCTaxi: 20 (one row per zone per hour).
- `persistence_lag` — rows back to the same entity's previous label, used by NoChange and temporal
  kappa. NYCTaxi: 20 (same zone, previous hour); YahooFinance: 80 (same ticker, previous day).
  Both must equal the number of entities per time step; steps are aligned to the absolute row
  index (warm-up included), so the stream must be a complete entity x time grid.

## Outputs (`results/`)

- `runs_raw.csv` — one row per block/dataset/variant/seed
- `master_summary.csv` and `E*/E*_*.csv` — mean/std over seeds
- `E*/windows.csv`, `drift_alarms.csv`, `feature_selections.csv`, `feature_importance.csv`,
  `recovery_time.csv`, `adaptation_events.csv` — per-run details
- `E*/stat_tests/` — Friedman, Nemenyi, Wilcoxon, ranks, CD diagrams

## Reproducibility

Runs are deterministic for a fixed seed: the same seed drives the stream generators and
the models. Timing and memory columns (`wall_ms`, `throughput`, `ram_hours_gb`, `peak_mb`,
latency) vary between runs. HDDM_W runs are serialised because MOA's `HDDM_W_Test` keeps
state in static fields.
