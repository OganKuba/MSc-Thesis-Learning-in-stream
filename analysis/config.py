"""Paths, dataset/variant orderings and plot style shared by the analysis."""
import os
from pathlib import Path

# Paths

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "stream" / "results"
REGRESSION_DIR = ROOT / "stream" / "results_regression"

# Output root; override with ANALYSIS_OUT to write elsewhere.
OUTPUT_DIR = Path(os.environ.get("ANALYSIS_OUT", RESULTS_DIR))
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

BLOCKS = ["E1", "E2", "E3", "E4", "E5"]
BLOCK_DIRS = {block: RESULTS_DIR / block for block in BLOCKS}
SUMMARY_FILES = {
    "E1": "E1_baselines.csv",
    "E2": "E2_adaptive.csv",
    "E3": "E3_ablation.csv",
    "E4": "E4_high_dynamics.csv",
    "E5": "E5_detectors.csv",
}
MASTER_SUMMARY_FILE = RESULTS_DIR / "master_summary.csv"

ARFF_FILES = {
    "NYCTaxi": ROOT / "preprocessing" / "nyc_taxi" / "data" / "arff" / "nyc_taxi.arff",
    "NHTS": ROOT / "preprocessing" / "data" / "arff" / "nhts.arff",
    "YahooFinance": ROOT / "preprocessing" / "yahoo_finance" / "data" / "arff" / "yahoo_finance.arff",
}

# Datasets

SYNTHETIC_DATASETS = {
    "SEA", "STAGGER", "Hyperplane", "RandomRBF",
    "FeatureDrift", "LED",
    "SEA-Low", "SEA-HiDyn",
    "FeatureDrift-Low", "FeatureDrift-HiDyn",
    "RandomRBF-Low", "RandomRBF-HiDyn",
    "STAGGER-HiDyn", "SEA-Grad", "LED-Grad",
}
REAL_DATASETS = {"YahooFinance", "NYCTaxi", "NHTS"}

DATASET_ORDER = [
    "SEA", "Hyperplane", "RandomRBF", "FeatureDrift", "LED",
    "SEA-Low", "SEA-HiDyn",
    "FeatureDrift-Low", "FeatureDrift-HiDyn",
    "RandomRBF-Low", "RandomRBF-HiDyn",
    "STAGGER-HiDyn", "SEA-Grad", "LED-Grad",
    "YahooFinance", "NYCTaxi", "NHTS",
]
DYNAMICS_ORDER = ["Low", "HiDyn"]

# Injected noise features, placed at the end of the feature vector.
NOISE_FEATURES = {
    "SEA": 5,
    "Hyperplane": 5,
    "RandomRBF": 5,
    "FeatureDrift": 5,
    "SEA-Low": 5,
    "SEA-HiDyn": 5,
    "FeatureDrift-Low": 5,
    "FeatureDrift-HiDyn": 5,
    "RandomRBF-Low": 5,
    "RandomRBF-HiDyn": 5,
    "SEA-Grad": 5,
    "STAGGER-HiDyn": 0,
    # LED: positions 0-3 and 7-10 swap segments at each drift; 11-23 are irrelevant throughout.
    "LED": 13,
    "LED-Grad": 13,
}

# Ground-truth drift centres ("continuous" = incremental drift with no change points).
# SEA positions hold since the EXP-2 generator fix (nested positions are relative).
DRIFT_POINTS_E1E3 = {
    "NHTS": [1156958, 2073892],   # first rows of the 2017 and 2022 editions (row indices of the current nhts.arff)
    "SEA": [25000, 50000, 75000],
    "Hyperplane": "continuous",
    "RandomRBF": "continuous",
    "FeatureDrift": [25000, 50000, 75000],
    "LED": [25000, 50000, 75000],
}
DRIFT_POINTS_E4E5 = {
    "SEA-Low": [25000, 50000, 75000],
    "SEA-HiDyn": [9090, 18180, 27270, 36360, 45450,
                  54540, 63630, 72720, 81810, 90900],
    "STAGGER-HiDyn": [9090, 18180, 27270, 36360, 45450,
                      54540, 63630, 72720, 81810, 90900],
    "SEA-Grad": [20000, 40000, 60000, 80000],
    "LED-Grad": [20000, 40000, 60000, 80000],
    "FeatureDrift-Low": [25000, 50000, 75000],
    "FeatureDrift-HiDyn": [9090, 18180, 27270, 36360, 45450,
                           54540, 63630, 72720, 81810, 90900],
    "RandomRBF-Low": "continuous",
    "RandomRBF-HiDyn": "continuous",
    "Hyperplane": "continuous",
    "RandomRBF": "continuous",
}
# Width of each drift in instances (abrupt drifts: absent = 1).
DRIFT_WIDTH = {"SEA-Grad": 5000, "LED-Grad": 5000}

# E5 datasets grouped by the drift types of H2.
DRIFT_TYPE = {
    "SEA-HiDyn": "sudden", "STAGGER-HiDyn": "sudden",
    "SEA-Grad": "gradual", "LED-Grad": "gradual",
    "Hyperplane": "incremental", "RandomRBF": "incremental",
}
DRIFT_TYPE_ORDER = ["sudden", "gradual", "incremental"]

DRIFT_POINTS_BY_BLOCK = {
    "E1": DRIFT_POINTS_E1E3,
    "E2": DRIFT_POINTS_E1E3,
    "E3": DRIFT_POINTS_E1E3,
    "E4": DRIFT_POINTS_E4E5,
    "E5": DRIFT_POINTS_E4E5,
}

# Datasets where kappa/accuracy saturate at ~1.0 and are left out of those tables
# (none now: STAGGER is only in E5, as STAGGER-HiDyn).
SATURATED_DATASETS_BY_BLOCK: dict[str, set[str]] = {}
SATURATED_METRICS = {"kappa_mean", "accuracy_mean"}

# Datasets that get per-dataset figures.
PER_DATASET_FIGURES = {
    "E1": ["SEA", "Hyperplane", "NHTS", "YahooFinance"],
    "E2": ["FeatureDrift", "Hyperplane"],
    "E3": ["SEA", "FeatureDrift", "Hyperplane", "NYCTaxi", "YahooFinance"],
    "E4": ["SEA-Low", "SEA-HiDyn", "FeatureDrift-Low", "FeatureDrift-HiDyn"],
    "E5": ["Hyperplane", "SEA-HiDyn"],
}

# Variants

E1_VARIANT_ORDER = ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1", "Majority", "NoChange"]
E2_VARIANT_ORDER = [
    "ARF",
    "ARF+S1", "ARF+S2", "ARF+S3", "ARF+S4",
    "SRP",
    "SRP+S1", "SRP+S2", "SRP+S3", "SRP+S4",
]
E3_VARIANT_ORDER = [
    "SRP", "SRP+S1", "SRP+S2", "SRP+S4", "DA-SRP-A", "DA-SRP-AB", "DA-SRP-ABC",
    "ARF", "ARF+S1", "ARF+S2", "ARF+S4", "DA-ARF-0", "DA-ARF-A", "DA-ARF-AB", "DA-ARF-ABC",
]
E4_VARIANT_ORDER = [
    "ARF", "ARF+S1", "ARF+S2", "ARF+S4", "DA-ARF-AB",
    "SRP", "SRP+S1", "SRP+S2", "SRP+S4", "DA-SRP-AB",
]
DETECTORS = ["ADWIN", "HDDM_A", "HDDM_W", "DDM"]
E5_MODELS = ["DA-ARF-AB", "DA-SRP-AB"]
E5_VARIANT_ORDER = [f"{m}+{d}" for m in E5_MODELS for d in DETECTORS]
VARIANT_ORDER_BY_BLOCK = {
    "E1": E1_VARIANT_ORDER,
    "E2": E2_VARIANT_ORDER,
    "E3": E3_VARIANT_ORDER,
    "E4": E4_VARIANT_ORDER,
    "E5": E5_VARIANT_ORDER,
}

# Statistics

# Model families: Friedman and average ranks are computed inside one family.
FAMILIES_BY_BLOCK = {
    "E1": {"all": E1_VARIANT_ORDER},
    "E2": {"ARF": E2_VARIANT_ORDER[:5], "SRP": E2_VARIANT_ORDER[5:]},
    "E3": {"SRP": E3_VARIANT_ORDER[:7], "ARF": E3_VARIANT_ORDER[7:]},
    "E4": {"ARF": E4_VARIANT_ORDER[:5], "SRP": E4_VARIANT_ORDER[5:]},
    "E5": {m: [f"{m}+{d}" for d in DETECTORS] for m in E5_MODELS},
}

# Metrics with a Nemenyi CD diagram per model family (tables.cd).
CD_DIAGRAM_METRICS = ["kappa"]   # recovery has too few datasets for a CD diagram

# RAM-Hours are reported in units of 1e-6 GB-h.
RAMH_SCALE = 1e6
RAMH_UNIT_TEX = r"$10^{-6}$ GB$\cdot$h"

# Plot style

PALETTE = ["#0173b2", "#de8f05", "#cc78bc", "#029e73", "#d55e00",
           "#fbafe4", "#949494", "#ca9161", "#ece133", "#56b4e9"]
SNS_STYLE = "whitegrid"
FONT_SCALE = 1.05
PLOT_RC = {
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.title_fontsize": 10,
    "figure.titlesize": 13,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
