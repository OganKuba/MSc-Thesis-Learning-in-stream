# Drift-aware feature selection for data stream classification

Source code of the MSc thesis experiments: adaptive feature selection (S1–S4) and the
drift-aware ensembles DA-SRP and DA-ARF, evaluated prequentially on synthetic and real-world streams.

| Directory | Contents |
|---|---|
| `preprocessing/` | Python scripts that build the real-world ARFF streams (Yahoo Finance, NYC Taxi, NHTS) |
| `stream/` | Java 17 / MOA experiments E1–E6 (see `stream/README.md`) |
| `analysis/` | Python scripts that produce the tables and figures of the thesis from the result CSVs |

## Requirements

- Linux or WSL with bash
- JDK 17 and Maven (Maven only fetches the dependencies into `~/.m2`)
- Python 3.12

## How to reproduce the results

The steps run in this order: data → experiments → tables and figures.
Synthetic streams are generated inside Java, so steps 1–2 are needed only for the real-world datasets.

### 1. Python environments

```bash
python3 -m venv preprocessing/.venv && preprocessing/.venv/bin/pip install -r preprocessing/requirements.txt
python3 -m venv analysis/.venv && analysis/.venv/bin/pip install -r analysis/requirements.txt
```

### 2. Real-world data (`preprocessing/`)

```bash
cd preprocessing
.venv/bin/python -m yahoo_finance.download   # daily prices via yfinance (a new download may differ slightly)
.venv/bin/python -m nyc_taxi.download        # TLC Yellow Taxi trip records 2022–2024 and the zone map
```

NHTS has no automatic download. Get the public-use CSV files of the 2009, 2017 and 2022 editions
from the NHTS download page, https://nhts.ornl.gov/downloads (also linked from the FHWA page
https://www.fhwa.dot.gov/policyinformation/nhts.cfm). If the NHTS site is unavailable, an archived
copy (CSV, SAS and documentation, archived in October 2025) is listed by the Data Rescue Project at
https://portal.datarescueproject.org/datasets/national-household-travel-survey/. Unpack them so that each edition folder holds the household, person and trip files
(names are matched case-insensitively, other files in the archives are not used):

| Folder | Files |
|---|---|
| `preprocessing/data/raw/nhts/2009/` | `HHV2PUB.csv`, `PERV2PUB.csv`, `DAYV2PUB.csv` |
| `preprocessing/data/raw/nhts/2017/` | `hhpub.csv`, `perpub.csv`, `trippub.csv` |
| `preprocessing/data/raw/nhts/2022/` | `hhv2pub.csv`, `perv2pub.csv`, `tripv2pub.csv` |

Then build all streams and check them:

```bash
.venv/bin/python -m run_all       # raw files -> feature CSVs -> ARFF (classification and E6 regression)
.venv/bin/python -m validation    # data checks, report in validation/report.md
```

### 3. Experiments (`stream/`)

```bash
cd stream
mvn dependency:resolve
mvn dependency:get -Dartifact=com.github.fracpete:sizeofag:1.1.0   # model-size agent for RAM-Hours
export JAVA_HOME=/path/to/jdk-17
bash run_smoke_tests.sh    # compile and run the smoke tests
bash run_experiments.sh    # E1–E5 -> stream/results/
bash run_regression.sh     # E6    -> stream/results_regression/
```

The experiment configurations in `stream/src/main/java/thesis/experiments/*.json` refer to the ARFF
files by absolute path. On a new machine, replace the prefix `/home/kubog/MSc-Thesis-Learning-in-stream`
with the path of your clone. The full E1–E5 run takes many hours; settings such as seeds and threads
are in the same JSON files.

### 4. Tables and figures (`analysis/`)

From the repository root:

```bash
analysis/.venv/bin/python -m analysis               # -> stream/results/tables and stream/results/figures
analysis/.venv/bin/python -m pytest analysis/tests -q
```

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`).
The Java experiments use MOA 2024.07.0, which is also licensed under GPL v3.0.
Third-party Python packages keep their own licences, for example `ta` (MIT).
