# Drift-aware feature selection for data stream classification

Source code of the MSc thesis experiments.

| Directory | Contents |
|---|---|
| `preprocessing/` | Python scripts that build the real-world ARFF streams (Yahoo Finance, NYC Taxi, NHTS) |
| `stream/` | Java 17 / MOA experiments E1–E6 (see `stream/README.md`) |
| `analysis/` | Python scripts that produce the tables and figures of the thesis from the result CSVs |

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`).
The Java experiments use MOA 2024.07.0, which is also licensed under GPL v3.0.
Third-party Python packages keep their own licences, for example `ta` (MIT).
