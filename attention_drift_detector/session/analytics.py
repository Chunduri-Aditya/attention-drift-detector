"""
Cross-session analytics: trends, heatmaps, weekly summaries.

Reads from SessionDB and produces both data structures and
a self-contained HTML analytics report (dark mode, charts drawn as SVG).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any

from .session_db import SessionDB, SessionRecord
from ..common.clock import local_time
from ..config.paths import REPORTS_DIR


class SessionAnalytics:
    def __init__(self, db: SessionDB | None = None) -> None:
        self._db = db or SessionDB()

    # ── data methods ──────────────────────────────────────────────────────────

    def all_completed(self, user_id: str | None = None, limit: int = 500) -> list[SessionRecord]:
        """Return sessions that have a recorded focus_ratio (i.e. ended cleanly)."""
        sessions = self._db.list_sessions(user_id=user_id, limit=limit)
        return [s for s in sessions if s.focus_ratio is not None and s.ended_at is not None]

    def focus_trend(self, n: int = 14, user_id: str | None = None) -> list[dict]:
        """Daily average focus% over the last N days."""
        sessions = self.all_completed(user_id=user_id)
        cutoff = datetime.utcnow() - timedelta(days=n)
        recent = [s for s in sessions if s.started_at and s.started_at >= cutoff]

        by_day: dict[date, list[float]] = defaultdict(list)
        for s in recent:
            day = local_time(s.started_at).date()
            by_day[day].append(s.focus_ratio * 100)

        # Fill in all N days (including zeros for missing days)
        result = []
        today = datetime.now().date()
        for i in range(n - 1, -1, -1):
            d = today - timedelta(days=i)
            vals = by_day.get(d, [])
            result.append({
                "date": d.isoformat(),
                "avg_focus": round(sum(vals) / len(vals), 1) if vals else None,
                "n_sessions": len(vals),
            })
        return result

    def focus_by_hour(self, user_id: str | None = None) -> list[dict]:
        """Average focus% by hour of day (0–23)."""
        sessions = self.all_completed(user_id=user_id)
        by_hour: dict[int, list[float]] = defaultdict(list)
        for s in sessions:
            if s.started_at:
                by_hour[local_time(s.started_at).hour].append(s.focus_ratio * 100)

        return [
            {
                "hour": h,
                "avg_focus": round(sum(vals) / len(vals), 1) if vals else None,
                "n_sessions": len(vals),
            }
            for h, vals in sorted(by_hour.items())
        ]

    def best_sessions(self, n: int = 5, user_id: str | None = None) -> list[SessionRecord]:
        sessions = self.all_completed(user_id=user_id)
        return sorted(sessions, key=lambda s: s.focus_ratio or 0, reverse=True)[:n]

    def worst_sessions(self, n: int = 5, user_id: str | None = None) -> list[SessionRecord]:
        sessions = self.all_completed(user_id=user_id)
        return sorted(sessions, key=lambda s: s.focus_ratio)[:n]

    def weekly_summary(self, user_id: str | None = None) -> dict[str, Any]:
        """Stats for the last 7 days."""
        sessions = self.all_completed(user_id=user_id)
        cutoff = datetime.utcnow() - timedelta(days=7)
        week = [s for s in sessions if s.started_at and s.started_at >= cutoff]

        if not week:
            return {"n_sessions": 0}

        durations = []
        for s in week:
            if s.ended_at and s.started_at:
                durations.append((s.ended_at - s.started_at).total_seconds() / 60)

        focus_vals = [s.focus_ratio * 100 for s in week]
        alerts = [s.drift_events or 0 for s in week]

        return {
            "n_sessions": len(week),
            "total_minutes": round(sum(durations), 1),
            "avg_focus_pct": round(sum(focus_vals) / len(focus_vals), 1),
            "best_focus_pct": round(max(focus_vals), 1),
            "worst_focus_pct": round(min(focus_vals), 1),
            "total_alerts": sum(alerts),
            "avg_alerts_per_session": round(sum(alerts) / len(alerts), 1),
        }

    # ── report ────────────────────────────────────────────────────────────────

    def generate_report(
        self,
        user_id: str | None = None,
        auto_open: bool = False,
    ) -> Path:
        """Generate an HTML analytics report."""
        trend = self.focus_trend(n=14, user_id=user_id)
        by_hour = self.focus_by_hour(user_id=user_id)
        summary = self.weekly_summary(user_id=user_id)
        best = self.best_sessions(n=5, user_id=user_id)
        worst = self.worst_sessions(n=5, user_id=user_id)
        all_s = self.all_completed(user_id=user_id)

        html = _render_report(trend, by_hour, summary, best, worst, all_s, user_id)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        slug = "_" + re.sub(r"[^A-Za-z0-9_-]", "", user_id) if user_id else ""
        out = REPORTS_DIR / f"analytics{slug}_{ts}.html"
        out.write_text(html, encoding="utf-8")

        if auto_open:
            import webbrowser
            webbrowser.open(out.as_uri())

        return out


# ── HTML renderer ─────────────────────────────────────────────────────────────

def _fmt_session(s: SessionRecord) -> str:
    started = local_time(s.started_at).strftime("%Y-%m-%d %H:%M") if s.started_at else "—"
    focus = f"{s.focus_ratio * 100:.0f}%" if s.focus_ratio is not None else "—"
    if s.ended_at and s.started_at:
        dur = f"{(s.ended_at - s.started_at).total_seconds() / 60:.1f}m"
    else:
        dur = "—"
    return f"<tr><td>{s.session_id[:8]}</td><td>{started}</td><td>{dur}</td><td>{focus}</td></tr>"


# Charts are drawn here as SVG, so that the page needs no internet. All of them show
# focus from 0 to 100% upwards.
_LEFT, _TOP, _BASE, _HEIGHT = 48, 12, 190, 220
_BLUE, _GREEN, _GRID, _PANEL = "#58a6ff", "#3fb950", "#30363d", "#161b22"


def _y(focus: float) -> float:
    return _BASE - (_BASE - _TOP) * focus / 100


def _dot(x: float, focus: float, note: str) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{_y(focus):.1f}" r="5" fill="{_BLUE}" stroke="{_PANEL}" stroke-width="2">'
        f"<title>{note}</title></circle>"
    )


def _count(sessions: int) -> str:
    return f"{sessions} session" if sessions == 1 else f"{sessions} sessions"


def _chart(name: str, width: int, marks: str, below: list[tuple[float, str]], since: str = "yet") -> str:
    if not marks:
        return f'<p class="meta">No session with a label {since}.</p>'
    grid = "".join(
        f'<line x1="{_LEFT}" x2="{width}" y1="{_y(focus):.1f}" y2="{_y(focus):.1f}" stroke="{_GRID}"/>'
        f'<text x="{_LEFT - 8}" y="{_y(focus) + 4:.1f}" text-anchor="end">{focus}%</text>'
        for focus in (0, 50, 100)
    )
    labels = "".join(f'<text x="{x:.1f}" y="{_HEIGHT - 10}" text-anchor="middle">{text}</text>' for x, text in below)
    return (
        f'<svg viewBox="0 0 {width} {_HEIGHT}" width="100%" role="img" aria-label="{name}" '
        f'font-size="12" fill="#8b949e">{grid}{marks}{labels}</svg>'
    )


def _trend_svg(trend: list[dict]) -> str:
    width = 960
    step = (width - _LEFT) / len(trend)
    days = [(_LEFT + (i + 0.5) * step, day) for i, day in enumerate(trend)]
    seen = [(x, day) for x, day in days if day["avg_focus"] is not None]
    line = ""
    if len(seen) > 1:
        points = " ".join(f"{x:.1f},{_y(day['avg_focus']):.1f}" for x, day in seen)
        line = f'<polyline points="{points}" fill="none" stroke="{_BLUE}" stroke-width="2" stroke-linejoin="round"/>'
    dots = "".join(
        _dot(x, day["avg_focus"], f"{day['date']}: {day['avg_focus']:.0f}% focus, {_count(day['n_sessions'])}")
        for x, day in seen
    )
    below = [(x, day["date"][5:]) for x, day in days]
    return _chart("Average focus per day, last 14 days", width, line + dots, below, "in the last 14 days")


def _hours_svg(by_hour: list[dict]) -> str:
    width = 480
    step = (width - _LEFT) / 24
    bars = "".join(
        f'<rect x="{_LEFT + hour["hour"] * step + 2:.1f}" y="{_y(hour["avg_focus"]):.1f}" width="{step - 4:.1f}" '
        f'height="{_BASE - _y(hour["avg_focus"]):.1f}" fill="{_GREEN}"><title>{hour["hour"]:02d}:00 to '
        f'{hour["hour"]:02d}:59: {hour["avg_focus"]:.0f}% focus, {_count(hour["n_sessions"])}</title></rect>'
        for hour in by_hour
    )
    below = [(_LEFT + (hour + 0.5) * step, f"{hour:02d}:00") for hour in (0, 6, 12, 18)]
    return _chart("Average focus by hour of day", width, bars, below)


def _duration_svg(sessions: list[SessionRecord]) -> str:
    width = 480
    lengths = [((s.ended_at - s.started_at).total_seconds() / 60, s) for s in sessions]
    longest = max((minutes for minutes, _ in lengths), default=0)
    step = next((n for n in (1, 2, 5, 10, 15, 30, 60, 120, 240, 480) if longest <= 4 * n), 1440)
    steps = max(1, math.ceil(longest / step))

    def x(minutes: float) -> float:
        return _LEFT + 10 + (width - _LEFT - 40) * minutes / (steps * step)

    dots = "".join(
        _dot(x(minutes), s.focus_ratio * 100, f"{s.session_id[:8]}: {minutes:.1f} minutes, {s.focus_ratio * 100:.0f}% focus")
        for minutes, s in lengths
    )
    return _chart("Focus and length of each session", width, dots, [(x(n * step), f"{n * step} min") for n in range(steps + 1)])


def _render_report(
    trend: list[dict],
    by_hour: list[dict],
    summary: dict,
    best: list[SessionRecord],
    worst: list[SessionRecord],
    all_sessions: list[SessionRecord],
    user_id: str | None,
) -> str:
    title = escape(f"Attention Analytics — {user_id or 'All Users'}")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Summary cards
    n = summary.get("n_sessions", 0)
    cards = [
        ("Sessions (7d)", str(n)),
        ("Total time (7d)", f"{summary.get('total_minutes', 0):.0f}m"),
        # Without a session there is no share to show. That is not the same as 0% focus.
        ("Avg focus (7d)", f"{summary['avg_focus_pct']:.0f}%" if n else "—"),
        ("Best session (7d)", f"{summary['best_focus_pct']:.0f}%" if n else "—"),
        ("Total alerts (7d)", str(summary.get("total_alerts", 0))),
        ("All sessions", str(len(all_sessions))),
    ]

    cards_html = "".join(
        f'<div class="card"><div class="card-val">{v}</div>'
        f'<div class="card-lbl">{l}</div></div>'
        for l, v in cards
    )

    best_rows = "".join(_fmt_session(s) for s in best)
    worst_rows = "".join(_fmt_session(s) for s in worst)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0d1117; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; padding: 2rem; }}
  h1 {{ font-size: 1.6rem; font-weight: 700; margin-bottom: 0.3rem; color: #58a6ff; }}
  .meta {{ font-size: 0.8rem; color: #8b949e; margin-bottom: 2rem; }}
  .cards {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 2rem; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 1rem 1.5rem; min-width: 130px; }}
  .card-val {{ font-size: 2rem; font-weight: 700; color: #58a6ff; }}
  .card-lbl {{ font-size: 0.75rem; color: #8b949e; margin-top: 0.25rem; }}
  .chart-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }}
  .chart-full {{ margin-bottom: 2rem; }}
  .chart-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 1rem; }}
  h2 {{ font-size: 1rem; font-weight: 600; color: #c9d1d9; margin-bottom: 0.75rem; }}
  .table-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th {{ text-align: left; color: #8b949e; font-weight: 500; padding: 0.4rem 0.6rem; border-bottom: 1px solid #30363d; }}
  td {{ padding: 0.4rem 0.6rem; border-bottom: 1px solid #21262d; }}
  .footer {{ font-size: 0.75rem; color: #484f58; margin-top: 2rem; text-align: center; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="meta">Generated {generated} · All data stored locally · Never transmitted</div>

<div class="cards">{cards_html}</div>

<div class="chart-full">
  <div class="chart-box">
    <h2>14-Day Focus Trend</h2>
    {_trend_svg(trend)}
  </div>
</div>

<div class="chart-row">
  <div class="chart-box">
    <h2>Focus by Hour of Day</h2>
    {_hours_svg(by_hour)}
  </div>
  <div class="chart-box">
    <h2>Session Duration vs Focus%</h2>
    {_duration_svg(all_sessions)}
  </div>
</div>

<div class="table-row">
  <div class="chart-box">
    <h2>Best Sessions</h2>
    <table>
      <tr><th>ID</th><th>Date</th><th>Dur</th><th>Focus</th></tr>
      {best_rows}
    </table>
  </div>
  <div class="chart-box">
    <h2>Worst Sessions</h2>
    <table>
      <tr><th>ID</th><th>Date</th><th>Dur</th><th>Focus</th></tr>
      {worst_rows}
    </table>
  </div>
</div>

<div class="footer">Attention Drift Detector · Session data is stored in a local SQLite file</div>
</body>
</html>"""
