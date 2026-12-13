"""Shared helpers: check results, report, ARFF reader and generic ARFF checks."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import config


@dataclass
class Result:
    dataset: str
    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)

    def add(self, dataset: str, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.results.append(Result(dataset, name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {dataset}: {name}" + (f" -- {detail}" if detail else ""))
        return ok

    @property
    def failed(self) -> list[Result]:
        return [r for r in self.results if not r.ok]

    def write_markdown(self, path: Path, data_dir: str) -> None:
        lines = [
            "# Data validation report",
            "",
            f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
            f"- Data: `{data_dir}`",
            f"- Checks: {len(self.results)}, passed: {len(self.results) - len(self.failed)}, failed: {len(self.failed)}",
            "",
        ]
        for dataset in dict.fromkeys(r.dataset for r in self.results):
            lines += [f"## {dataset}", "", "| Check | Status | Detail |", "|---|---|---|"]
            for r in self.results:
                if r.dataset == dataset:
                    detail = r.detail.replace("|", "\\|")
                    lines.append(f"| {r.name} | {'PASS' if r.ok else '**FAIL**'} | {detail} |")
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")


class Paths:
    """Output files from config, or the same file names inside an override directory."""

    def __init__(self, override_dir: str | None = None):
        self.override = Path(override_dir) if override_dir else None

    def __call__(self, config_attr: str) -> Path:
        path = getattr(config, config_attr)
        return self.override / Path(path).name if self.override else Path(path)


def read_arff(path: Path) -> tuple[list[tuple[str, str]], pd.DataFrame]:
    """Attributes [(name, type)] and the data; '?' becomes NaN."""
    attrs, header_lines = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            header_lines += 1
            s = line.strip()
            if s.upper().startswith("@ATTRIBUTE"):
                m = re.match(r"@ATTRIBUTE\s+('.*?'|\S+)\s+(.*)$", s, re.IGNORECASE)
                attrs.append((m.group(1).strip("'"), m.group(2).strip()))
            elif s.upper() == "@DATA":
                break
    names = [a for a, _ in attrs]
    df = pd.read_csv(path, skiprows=header_lines, header=None, names=names, quotechar="'",
                     na_values=["?"], keep_default_na=False, low_memory=False)
    return attrs, df


def nominal_values(arff_type: str) -> list[str] | None:
    if not arff_type.startswith("{"):
        return None
    return [v.strip().strip("'") for v in arff_type.strip("{}").split(",")]


def check_arff(report: Report, dataset: str, path: Path, n_features: int, target: str,
               classes: list[str] | None, expected_rows: int | None = None) -> pd.DataFrame | None:
    """Generic ARFF checks; returns the data for dataset-specific checks."""
    if not report.add(dataset, f"{path.name} exists", path.exists(), str(path)):
        return None
    attrs, df = read_arff(path)
    names = [a for a, _ in attrs]
    report.add(dataset, f"{path.name}: {n_features} features + target, target last",
               len(attrs) == n_features + 1 and names[-1] == target, f"{len(attrs) - 1} features, last = {names[-1]}")
    report.add(dataset, f"{path.name}: unique attribute names", len(set(names)) == len(names))
    if expected_rows is not None:
        report.add(dataset, f"{path.name}: row count", len(df) == expected_rows, f"{len(df):,} (expected {expected_rows:,})")
    report.add(dataset, f"{path.name}: no missing values", int(df.isna().sum().sum()) == 0,
               f"{int(df.isna().sum().sum())} missing")

    numeric = [a for a, t in attrs if t.upper() == "NUMERIC"]
    non_finite = int((~np.isfinite(df[numeric].to_numpy(dtype=float))).sum()) if numeric else 0
    report.add(dataset, f"{path.name}: numeric values finite", non_finite == 0, f"{non_finite} non-finite")

    bad_nominal = []
    for a, t in attrs:
        allowed = nominal_values(t)
        if allowed is not None and not set(df[a].astype(str).unique()) <= set(allowed):
            bad_nominal.append(a)
    report.add(dataset, f"{path.name}: nominal values within header", not bad_nominal, ", ".join(bad_nominal))

    constant = [c for c in names[:-1] if df[c].nunique(dropna=True) <= 1]
    report.add(dataset, f"{path.name}: no constant feature", not constant, ", ".join(constant))

    if classes is not None:
        declared = nominal_values(dict(attrs)[target]) or []
        shares = df[target].astype(str).value_counts(normalize=True)
        report.add(dataset, f"{path.name}: target classes", sorted(declared) == sorted(classes)
                   and set(shares.index) == set(classes),
                   ", ".join(f"{k} {v:.1%}" for k, v in shares.sort_index().items()))
    return df


def iqr_spread(df: pd.DataFrame, by: str, column: str) -> float:
    """Max/min ratio of per-group interquartile ranges (cross-entity scale comparability)."""
    q = df.groupby(by)[column].quantile([0.25, 0.75]).unstack()
    iqr = (q[0.75] - q[0.25]).replace(0, np.nan).dropna()
    return float(iqr.max() / iqr.min()) if len(iqr) else float("nan")
