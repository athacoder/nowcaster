"""Static status site and JSON API, built from the committed predictions and record.

Everything shown comes from files in the repository, so the page can be rebuilt by anyone
and never shows a number that is not also in git history.
"""

import html
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nowcaster import conformal, live

CHART_MONTHS = 48


def predictions(predictions_dir: Path) -> list[dict[str, Any]]:
    files = sorted(predictions_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


def publication(predictions_dir: Path) -> pd.DataFrame:
    path = predictions_dir / "publication.csv"
    if not path.exists():
        return pd.DataFrame(columns=["month", "published", "verified_before_release", "note"])
    return pd.read_csv(path, dtype=str).fillna("")


def record(predictions_dir: Path) -> pd.DataFrame:
    path = predictions_dir / "record.csv"
    return pd.read_csv(path, dtype={"month": str}) if path.exists() else pd.DataFrame()


def live_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers over verified, scored months, for the primary model only."""
    if table.empty:
        return {"months": 0}
    rows = table[table["actual"].notna()]
    rows = rows[rows["verified_before_release"].astype(str).str.lower() == "true"]
    if "primary" in rows:
        rows = rows[rows["primary"].astype(str).str.lower() == "true"]
    if rows.empty:
        return {"months": 0}
    as_bool = rows["inside_95"].astype(str).str.lower() == "true"
    return {
        "months": len(rows),
        "mae": round(float(rows["abs_error"].mean()), 3),
        "inside_95": int(as_bool.sum()),
    }


def backtest_coverage(backtest: pd.DataFrame, model: str) -> dict[str, Any]:
    errors = (backtest[model] - backtest["actual"]).abs()
    out: dict[str, Any] = {"months_scored": len(errors), "mae": round(float(errors.mean()), 3),
                           "first": str(errors.index[0]), "last": str(errors.index[-1])}
    for level in conformal.LEVELS:
        share, width, months = conformal.coverage(errors, level)
        out[f"covered_{round(level * 100)}"] = round(share, 3)
        out[f"width_{round(level * 100)}"] = round(width, 2)
        out["months_with_interval"] = months
    return out


def _chart(backtest: pd.DataFrame | None, preds: list[dict[str, Any]],
           table: pd.DataFrame) -> str:
    """Inline SVG: recent backtest (grey) then live forecasts with their 95% interval."""
    points: list[tuple[str, float | None, float | None, tuple[float, float] | None, bool]] = []
    if backtest is not None and not backtest.empty:
        recent = backtest.tail(CHART_MONTHS)
        errors = (backtest[live.PRIMARY] - backtest["actual"]).abs()
        widths = conformal.online_half_widths(errors, 0.95)
        for month, row in recent.iterrows():
            width = widths.get(month, np.nan)
            band = None if np.isnan(width) else (row[live.PRIMARY] - width,
                                                 row[live.PRIMARY] + width)
            points.append((str(month), float(row["actual"]), float(row[live.PRIMARY]), band,
                           False))
    seen = {p[0] for p in points}
    actual_by_month: dict[str, float] = {}
    if not table.empty:
        firsts = table.dropna(subset=["actual"]).groupby("month")["actual"].first()
        actual_by_month = {str(k): float(v) for k, v in firsts.items()}
    for prediction in preds:
        month = prediction["month"]
        primary = prediction["models"][prediction.get("primary", live.PRIMARY)]
        actual = actual_by_month.get(month)
        low, high = primary["interval_95"]
        entry = (month, actual, float(primary["mom"]), (float(low), float(high)), True)
        points = [p for p in points if p[0] != month] if month in seen else points
        points.append(entry)
    if not points:
        return "<p>No data yet.</p>"

    width, height, pad_l, pad_r, pad_t, pad_b = 860, 300, 44, 12, 14, 34
    values = [v for p in points for v in (p[1], p[2]) if v is not None]
    values += [v for p in points if p[3] for v in p[3] if np.isfinite(v)]
    low, high = min(values + [0.0]), max(values + [0.0])
    span = (high - low) or 1.0
    low, high = low - 0.05 * span, high + 0.05 * span

    def x(i: int) -> float:
        return pad_l + (width - pad_l - pad_r) * (i + 0.5) / len(points)

    def y(v: float) -> float:
        return pad_t + (height - pad_t - pad_b) * (high - v) / (high - low)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             'aria-label="Forecast against actual, month-on-month percent change">']
    for tick in np.linspace(low, high, 5):
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(tick):.1f}" '
                     f'y2="{y(tick):.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y(tick) + 4:.1f}" class="tick" '
                     f'text-anchor="end">{tick:.1f}</text>')
    parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(0):.1f}" y2="{y(0):.1f}" '
                 'class="zero"/>')
    for i, (month, actual, forecast, band, is_live) in enumerate(points):
        cls = "live" if is_live else "back"
        if band and all(np.isfinite(band)):
            parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(band[0]):.1f}" '
                         f'y2="{y(band[1]):.1f}" class="band {cls}"/>')
        if forecast is not None:
            parts.append(f'<circle cx="{x(i):.1f}" cy="{y(forecast):.1f}" r="3" '
                         f'class="fc {cls}"><title>{month} forecast {forecast:.2f}</title>'
                         '</circle>')
        if actual is not None:
            parts.append(f'<rect x="{x(i) - 3:.1f}" y="{y(actual) - 3:.1f}" width="6" '
                         f'height="6" class="act"><title>{month} actual {actual:.2f}'
                         '</title></rect>')
        if i % 6 == 0 or is_live:
            parts.append(f'<text x="{x(i):.1f}" y="{height - 12}" class="tick" '
                         f'text-anchor="middle">{month}</text>')
    parts.append("</svg>")
    return "".join(parts)


def health(predictions_dir: Path, collected_dir: Path, today: date) -> dict[str, Any]:
    """Input freshness from committed files. Warnings, not failures: the daily run already
    fails on the errors that need action."""
    checks: list[dict[str, str]] = []
    outage = collected_dir / "dca_outage.csv"
    if outage.exists():
        since = outage.read_text(encoding="utf-8").strip().split(",")[-1]
        checks.append({"source": "DCA daily prices", "state": "down",
                       "detail": f"page unreachable since {since}; days lost cannot be refetched"})
    else:
        pages = sorted((collected_dir / "dca_pages").glob("Dailyprices_*.html.gz"))
        last = pages[-1].name.split("_")[1].split(".")[0] if pages else "never"
        stale = last == "never" or (today - date.fromisoformat(last)).days > 2
        checks.append({"source": "DCA daily prices", "state": "stale" if stale else "ok",
                       "detail": f"last page saved {last}"})
    preds = predictions(predictions_dir)
    last_pred = preds[-1]["month"] if preds else "none"
    checks.append({"source": "Predictions", "state": "ok", "detail": f"latest month {last_pred}"})
    pub = publication(predictions_dir)
    missed = pub[pub["note"].str.startswith("missed")]["month"].tolist()
    if missed:
        checks.append({"source": "Live record", "state": "gap",
                       "detail": "missed months (CPI out before a prediction): "
                                 + ", ".join(missed)})
    return {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "checks": checks}


def build(predictions_dir: Path, collected_dir: Path, backtest_path: Path, out: Path,
          repo_url: str, today: date) -> Path:
    preds = predictions(predictions_dir)
    table = record(predictions_dir)
    pub = publication(predictions_dir)
    backtest = None
    if backtest_path.exists():
        backtest = pd.read_csv(backtest_path, index_col=0)
        backtest.index = pd.PeriodIndex(backtest.index, freq="M")
    status = health(predictions_dir, collected_dir, today)
    summary = live_summary(table)
    coverage = backtest_coverage(backtest, live.PRIMARY) if backtest is not None else None

    api = out / "api"
    api.mkdir(parents=True, exist_ok=True)
    latest = preds[-1] if preds else {}
    (api / "latest.json").write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
    (api / "record.json").write_text(
        json.dumps({"live": summary, "backtest": coverage,
                    "rows": json.loads(table.to_json(orient="records")) if not table.empty
                    else [], "publication": pub.to_dict(orient="records")}, indent=2) + "\n",
        encoding="utf-8")
    (api / "health.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    esc = html.escape
    if latest:
        name = latest.get("primary", live.PRIMARY)
        entry = latest["models"][name]
        fallback = f' <span class="tag">fallback: {esc(latest["fallback"])}</span>' \
            if "fallback" in latest else ""
        headline = (
            f'<p class="big">{esc(latest["month"])}: <b>{entry["mom"]:+.2f}%</b> month on '
            f'month{fallback}</p><p>80% interval {entry["interval_80"][0]:+.2f} to '
            f'{entry["interval_80"][1]:+.2f}; 95% interval {entry["interval_95"][0]:+.2f} to '
            f'{entry["interval_95"][1]:+.2f}; implied year on year {entry["yoy"]:.2f}%. '
            f'Model <code>{esc(name)}</code>, made {esc(latest["made_at"])}, code '
            f'<a href="{repo_url}/commit/{esc(latest.get("code_commit", ""))}">'
            f'{esc(latest.get("code_commit", "")[:7])}</a>.</p>')
    else:
        headline = "<p>No prediction yet.</p>"

    rows_html = []
    for _, row in pub.iterrows():
        month = row["month"]
        scored = table[(table["month"] == month)] if not table.empty else table
        if not scored.empty and "primary" in scored:
            primary = scored[scored["primary"].astype(str).str.lower() == "true"]
            scored = primary if not primary.empty else scored.head(1)
        first = scored.iloc[0] if not scored.empty else None
        forecast = f"{first['forecast']:+.2f}" if first is not None else "&ndash;"
        actual = (f"{first['actual']:+.2f}" if first is not None and pd.notna(first["actual"])
                  else "&ndash;")
        inside = ("&ndash;" if first is None or pd.isna(first["actual"])
                  else ("yes" if str(first["inside_95"]).lower() == "true" else "<b>no</b>"))
        verified = "yes" if row["verified_before_release"] == "true" else "no"
        rows_html.append(f"<tr><td>{esc(month)}</td><td>{forecast}</td><td>{actual}</td>"
                         f"<td>{inside}</td><td>{verified}</td><td>{esc(row['note'])}</td></tr>")

    live_line = (f"{summary['months']} verified month(s) scored; MAE {summary['mae']:.2f} pp; "
                 f"{summary['inside_95']} of {summary['months']} inside the 95% interval."
                 if summary["months"] else
                 "No verified month has been scored yet. The first one is December 2026 "
                 "(CPI due about 12 January 2027).")
    back_line = (f"Backtest, {coverage['months_scored']} months ({coverage['first']} to "
                 f"{coverage['last']}), recomputed at build time: MAE {coverage['mae']:.3f} pp; "
                 f"95% interval covered {coverage['covered_95']:.1%} of "
                 f"{coverage['months_with_interval']} months (width {coverage['width_95']} pp)."
                 if coverage else "Backtest file not available in this build.")
    health_rows = "".join(f'<tr><td>{esc(c["source"])}</td><td class="s-{esc(c["state"])}">'
                          f'{esc(c["state"])}</td><td>{esc(c["detail"])}</td></tr>'
                          for c in status["checks"])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nowcaster: India food inflation nowcast</title>
<style>
:root {{ color-scheme: light dark; --fg:#1d1d1f; --muted:#666; --bg:#fff; --line:#ddd;
  --live:#1f6feb; --back:#9a9a9a; --act:#c2410c; }}
@media (prefers-color-scheme: dark) {{ :root {{ --fg:#e8e8e8; --muted:#aaa; --bg:#141414;
  --line:#333; --live:#58a6ff; --back:#777; --act:#fb923c; }} }}
body {{ font: 15px/1.5 system-ui, sans-serif; color:var(--fg); background:var(--bg);
  max-width: 920px; margin: 2rem auto; padding: 0 1rem; }}
h1 {{ font-size: 1.5rem; margin-bottom: .2rem; }} h2 {{ font-size: 1.1rem; margin-top: 2rem; }}
.muted {{ color: var(--muted); }} .big {{ font-size: 1.3rem; margin: .4rem 0; }}
.tag {{ font-size: .8rem; border: 1px solid var(--line); padding: 1px 6px; border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
td, th {{ border-bottom: 1px solid var(--line); padding: 4px 6px; text-align: left; }}
svg {{ width: 100%; height: auto; }} .grid {{ stroke: var(--line); }}
.zero {{ stroke: var(--muted); }} .tick {{ font-size: 10px; fill: var(--muted); }}
.band {{ stroke-width: 3; opacity: .35; }} .band.back {{ stroke: var(--back); }}
.band.live {{ stroke: var(--live); opacity: .6; }}
.fc.back {{ fill: var(--back); }} .fc.live {{ fill: var(--live); }} .act {{ fill: var(--act); }}
.s-down, .s-stale, .s-gap {{ color: var(--act); font-weight: 600; }}
</style></head><body>
<h1>nowcaster</h1>
<p class="muted">A forecast of India's monthly CPI Food and Beverages change, published
before MoSPI's release and scored after it. Built {today.isoformat()} from
<a href="{repo_url}">{repo_url.removeprefix("https://")}</a>.</p>

<h2>Latest forecast</h2>
{headline}

<h2>Forecast against actual</h2>
<p class="muted">Grey: backtest (forecast made with data available at the time, then scored).
Blue: live forecasts. Orange squares: released CPI. Bars: 95% interval.</p>
{_chart(backtest, preds, table)}
<p>{back_line}</p>

<h2>Live record</h2>
<p>{live_line}</p>
<table><tr><th>Month</th><th>Forecast</th><th>Actual</th><th>Inside 95%</th>
<th>Pushed before release</th><th>Note</th></tr>{"".join(rows_html)}</table>
<p class="muted">Only a push to the public repository before the release counts as proof that
a forecast came first. Months that fail this are shown, not hidden.</p>

<h2>Inputs</h2>
<table><tr><th>Source</th><th>State</th><th>Detail</th></tr>{health_rows}</table>

<h2>API</h2>
<p><a href="api/latest.json">api/latest.json</a> &middot;
<a href="api/record.json">api/record.json</a> &middot;
<a href="api/health.json">api/health.json</a></p>
</body></html>
"""
    index = out / "index.html"
    index.write_text(page, encoding="utf-8")
    return index


def new_misses(table: pd.DataFrame, alerted: set[str]) -> list[dict[str, Any]]:
    """Verified primary forecasts whose actual fell outside the 95% interval, not yet alerted.

    A miss opens an issue and nothing else: the model is not retrained or switched on one
    miss, since that would be tuning on the test set.
    """
    if table.empty or "primary" not in table:
        return []
    rows = table[table["actual"].notna()]
    rows = rows[rows["verified_before_release"].astype(str).str.lower() == "true"]
    rows = rows[rows["primary"].astype(str).str.lower() == "true"]
    rows = rows[rows["inside_95"].astype(str).str.lower() == "false"]
    return [{str(k): v for k, v in row.items()} for row in rows.to_dict(orient="records")
            if row["month"] not in alerted]
