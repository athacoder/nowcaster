import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nowcaster import report

PREDICTION = {
    "made_at": "2026-12-08T18:00:00+00:00", "month": "2026-12", "target": "food_mom_pct",
    "primary": "arimax_vegetables",
    "models": {
        "arimax_vegetables": {"mom": 0.5, "interval_80": [0.0, 1.0],
                              "interval_95": [-0.5, 1.5], "yoy": 4.1},
        "arima": {"mom": 0.8, "interval_80": [0.1, 1.5], "interval_95": [-1.0, 2.6],
                  "yoy": 4.4},
    },
    "code_commit": "abcdef1234567",
}
RECORD = (
    "month,made_at,model,primary,forecast,actual,abs_error,inside_80,inside_95,"
    "verified_before_release\n"
    "2026-12,x,arimax_vegetables,True,0.5,2.0,1.5,False,False,True\n"
    "2026-12,x,arima,False,0.8,2.0,1.2,False,True,True\n"
)


def _folder(tmp_path: Path) -> Path:
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "2026-12.json").write_text(json.dumps(PREDICTION), encoding="utf-8")
    (predictions / "record.csv").write_text(RECORD, encoding="utf-8")
    (predictions / "publication.csv").write_text(
        "month,published,verified_before_release,note\n2026-12,2026-12-08,true,pushed\n",
        encoding="utf-8")
    return predictions


def test_new_misses_only_verified_primary_and_not_yet_alerted(tmp_path: Path) -> None:
    table = report.record(_folder(tmp_path))
    misses = report.new_misses(table, alerted=set())
    assert [(m["month"], m["model"]) for m in misses] == [("2026-12", "arimax_vegetables")]
    assert report.new_misses(table, alerted={"2026-12"}) == []


def test_new_misses_ignores_old_record_without_primary_column() -> None:
    table = pd.DataFrame({"month": ["2026-10"], "actual": [1.0], "inside_95": [False],
                          "verified_before_release": [True]})
    assert report.new_misses(table, alerted=set()) == []


def test_live_summary_counts_primary_verified_rows(tmp_path: Path) -> None:
    summary = report.live_summary(report.record(_folder(tmp_path)))
    assert summary == {"months": 1, "mae": 1.5, "inside_95": 0}


def test_build_writes_page_and_api(tmp_path: Path) -> None:
    predictions = _folder(tmp_path)
    collected = tmp_path / "collected"
    (collected / "dca_pages").mkdir(parents=True)
    (collected / "dca_outage.csv").write_text("down_since,2026-12-10\n", encoding="utf-8")
    months = pd.period_range("2016-01", periods=60, freq="M")
    rng = np.random.default_rng(0)
    actual = rng.normal(size=60)
    backtest = pd.DataFrame({"actual": actual, "arimax_vegetables": actual + rng.normal(
        scale=0.3, size=60)}, index=months.astype(str))
    backtest.to_csv(tmp_path / "backtest.csv")

    index = report.build(predictions, collected, tmp_path / "backtest.csv", tmp_path / "site",
                         "https://github.com/x/y", date(2026, 12, 17))
    page = index.read_text(encoding="utf-8")
    assert "+0.50%" in page and "<svg" in page and "down" in page
    latest = json.loads((tmp_path / "site" / "api" / "latest.json").read_text(encoding="utf-8"))
    assert latest["month"] == "2026-12"
    record = json.loads((tmp_path / "site" / "api" / "record.json").read_text(encoding="utf-8"))
    assert record["live"]["months"] == 1
    assert record["backtest"]["months_with_interval"] == 60 - 36


def test_build_without_backtest_or_predictions(tmp_path: Path) -> None:
    (tmp_path / "predictions").mkdir()
    index = report.build(tmp_path / "predictions", tmp_path / "collected",
                         tmp_path / "missing.csv", tmp_path / "site",
                         "https://github.com/x/y", date(2026, 12, 17))
    assert "No prediction yet" in index.read_text(encoding="utf-8")
