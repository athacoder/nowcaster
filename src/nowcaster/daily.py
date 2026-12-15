"""Decisions for the daily run: which month to predict and which to score.

Kept apart from the I/O in `cli._daily` so each rule has a test.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd

Released = Callable[[pd.Period], bool]

# WFP usually publishes month t around the 5th of t+1 and the CPI comes out around the 12th.
# The 2026-11 file was still missing on 14 December, after the release, so that month was
# missed. Waiting past the 9th risks another miss, since GitHub has started scheduled runs
# up to 16 hours late. Rule written 2026-12-15, before the first month it applies to.
WFP_DEADLINE_DAY = 9


def wfp_deadline(month: pd.Period) -> date:
    """The day from which `month` is predicted without its WFP prices."""
    following = month + 1
    return date(following.year, following.month, WFP_DEADLINE_DAY)


def price_decision(
    month: pd.Period, wfp_through: pd.Period, today: date
) -> Literal["predict", "wait", "fallback"]:
    """Predict once WFP has `month`; wait for it until the deadline; then fall back."""
    if wfp_through >= month:
        return "predict"
    return "fallback" if today >= wfp_deadline(month) else "wait"


def predicted_months(predictions_dir: Path) -> list[pd.Period]:
    return sorted(
        pd.Period(path.stem, freq="M")
        for path in predictions_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].json")
    )


def target_month(predictions_dir: Path, released: Released) -> tuple[pd.Period, list[pd.Period]]:
    """The first month after the last prediction whose CPI is not out yet, and the months
    passed over on the way: their CPI came out before they were predicted, so they are
    missed, never predicted late.
    """
    month = predicted_months(predictions_dir)[-1] + 1
    missed = []
    while released(month):
        missed.append(month)
        month += 1
    return month, missed


def logged_months(predictions_dir: Path) -> set[str]:
    """Months already listed in `publication.csv`."""
    path = predictions_dir / "publication.csv"
    if not path.exists():
        return set()
    return set(pd.read_csv(path, dtype=str)["month"])


def unscored(predictions_dir: Path) -> list[pd.Period]:
    """Predicted months with no actual value in `record.csv` yet."""
    record_path = predictions_dir / "record.csv"
    scored: set[str] = set()
    if record_path.exists():
        record = pd.read_csv(record_path, dtype={"month": str})
        scored = set(record.loc[record["actual"].notna(), "month"])
    return [month for month in predicted_months(predictions_dir) if str(month) not in scored]
