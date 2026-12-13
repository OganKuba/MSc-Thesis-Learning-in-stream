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

NHTS has no automatic download. The public-use CSV files of the 2009, 2017 and 2022 editions are
needed. Sources, as checked on 2026-12-14:

- **Official:** the NHTS download page https://nhts.ornl.gov/downloads, also linked from the FHWA
  page https://www.fhwa.dot.gov/policyinformation/nhts.cfm. Neither site responded on 2026-12-14.
- **Archived copy (all three editions):** DataLumos project 239283, archived in October 2025 by the
  Data Rescue Project, https://www.datalumos.org/datalumos/project/239283/version/V1/view.
  Its folders hold `2009/Ascii.zip`, `2017/csv.zip` and `2022/csv.zip`. The pages open in a web
  browser (scripted requests are refused), and downloading requires a free ICPSR login.
  The listed sizes of the 2009 and 2017 archives match the files used for the thesis, but their
  contents were not compared.
- **2022 only, without login:** an unofficial copy in a third-party GitHub repository, pinned to one commit:
  [hhv2pub.csv](https://raw.githubusercontent.com/CKalitin/robotaxi-model/0b0253669093c5431957af14c5e295c07fd1bc8d/datasets/NHTS_2022/hhv2pub.csv),
  [perv2pub.csv](https://raw.githubusercontent.com/CKalitin/robotaxi-model/0b0253669093c5431957af14c5e295c07fd1bc8d/datasets/NHTS_2022/perv2pub.csv),
  [tripv2pub.csv](https://raw.githubusercontent.com/CKalitin/robotaxi-model/0b0253669093c5431957af14c5e295c07fd1bc8d/datasets/NHTS_2022/tripv2pub.csv).
  Compared with the files used for the thesis, they have the same rows, in the same order, with identical
  values in every column, plus extra columns that the pipeline does not read.

Unpack the files so that each edition folder holds the household, person and trip files
(names are matched case-insensitively, other files are not used; in the 2009 archive the CSV files
are in its `Ascii/` folder and must be moved up into `2009/`):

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

## Results

The results reported in the thesis are attached to the release
[`thesis-2026-12-results`](https://github.com/OganKuba/MSc-Thesis-Learning-in-stream/releases/tag/thesis-2026-12-results)
(E1–E5 run on 2026-11-30 with commit `a42db57`, E6 on 2026-12-07; later Java commits change only
comments and getters). `results_summary.zip` holds `master_summary.csv`, `runs_raw.csv`,
`E6_regression.csv` and the generated tables. `results_full.zip` also holds the per-run logs and the
figures: unpacked in the repository root, it restores `stream/results/` and `stream/results_regression/`,
so step 4 can be run without repeating step 3.

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`).
The Java experiments use MOA 2024.07.0, which is also licensed under GPL v3.0.
Third-party Python packages keep their own licences, for example `ta` (MIT).
