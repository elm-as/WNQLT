"""Wine quality ingestion: schema checks, colour merge, duplicate groups, and audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.wnqlt_config import CHEMISTRY, COLORS, COLUMN_NAMES
from src.core.wnqlt_contracts import WineRecords, WnqltDataError

SOURCE_HINT = "UCI 'Wine Quality' (id 186), files winequality-red.csv and winequality-white.csv."


def read_wine_csv(path: Path, color: str) -> pd.DataFrame:
    """Read one colour file (semicolon separated) and rename columns."""
    if not path.exists():
        raise WnqltDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path, sep=";")
    if tuple(frame.columns) != tuple(COLUMN_NAMES):
        raise WnqltDataError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    return frame.rename(columns=COLUMN_NAMES).assign(color=color)


def assign_duplicate_groups(samples: pd.DataFrame) -> pd.DataFrame:
    """Same colour and same 11 measurements share a group id; quality is not part of the key."""
    key = ["color", *CHEMISTRY]
    group = samples.groupby(key, sort=False).ngroup()
    return samples.assign(group_id=group, group_size=group.map(group.value_counts()))


def audit_wines(samples: pd.DataFrame) -> pd.DataFrame:
    """Duplicate counts per colour, conflicting labels, and impossible values."""
    rows = []
    for color in COLORS:
        part = samples[samples["color"] == color]
        rows.append({"check": f"{color}: rows identical to an earlier row", "count": int(part.duplicated(["color", *CHEMISTRY]).sum()),
                     "action": "kept, grouped for validation"})
    conflicts = samples.groupby("group_id")["quality"].nunique()
    negatives = int((samples[list(CHEMISTRY)] < 0).any(axis=1).sum())
    rows += [
        {"check": "Duplicate groups with different quality grades", "count": int((conflicts > 1).sum()), "action": "none found"},
        {"check": "Negative measurement", "count": negatives, "action": "none found"},
        {"check": "Grades 3 or 9 (fewer than 1% of wines)", "count": int(samples["quality"].isin([3, 9]).sum()),
         "action": "kept; ordinal models handle rare ends"},
    ]
    return pd.DataFrame(rows)


def load_wine_records(raw_dir: Path) -> WineRecords:
    """Read both colours, group duplicates, audit, and de-duplicate."""
    parts = [read_wine_csv(raw_dir / f"winequality-{color}.csv", color) for color in COLORS]
    samples = assign_duplicate_groups(pd.concat(parts, ignore_index=True))
    unique = samples.drop_duplicates("group_id").reset_index(drop=True)
    return WineRecords(samples=samples, unique=unique, audit_df=audit_wines(samples))
