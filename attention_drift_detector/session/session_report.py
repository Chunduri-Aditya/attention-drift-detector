"""
Post-session HTML report generator.

Produces an HTML file with:
  - Attention timeline (state over time, color-coded)
  - State distribution bar chart
  - Key stats: total time, focus %, longest focus streak, drift alerts
  - Privacy note at the bottom

Usage
-----
    from attention_drift_detector.session.session_report import SessionReportGenerator
    from attention_drift_detector.session.session_db import SessionDB

    db = SessionDB()
    events = db.get_events(session_id)
    session = db.get_session(session_id)
    gen = SessionReportGenerator()
    path = gen.generate(session, events)
"""
from __future__ import annotations

import webbrowser
from datetime import datetime, timedelta
from html import escape
from itertools import groupby
from pathlib import Path
from typing import Sequence

from ..common.clock import local_time
from ..common.enums import AttentionState
from ..common.types import AttentionEvent, SessionRecord
from ..config.paths import REPORTS_DIR

# Map states to display-friendly colors (consistent with overlay palette)
_STATE_COLORS: dict[AttentionState, str] = {
    AttentionState.FOCUSED: "#3CB44B",   # green
    AttentionState.DRIFTING: "#4578E6",  # blue
    AttentionState.ABSENT: "#E63946",    # red
}

_STATE_LABELS: dict[AttentionState, str] = {
    AttentionState.FOCUSED: "Focused",
    AttentionState.DRIFTING: "Drifting",
    AttentionState.ABSENT: "Absent",
}


class SessionReportGenerator:
    def __init__(self, reports_dir: Path = REPORTS_DIR) -> None:
        self._reports_dir = reports_dir
        self._reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        session: SessionRecord,
        events: Sequence[AttentionEvent],
        auto_open: bool = False,
    ) -> Path:
        """
        Build the HTML report and return its path.
        Optionally open in the default browser.
        """
        stats = _compute_stats(events, session)
        html = _render_html(session, events, stats)

        ts = session.started_at.strftime("%Y%m%d_%H%M%S")
        out_path = self._reports_dir / f"session_{session.session_id[:8]}_{ts}.html"
        out_path.write_text(html, encoding="utf-8")

        if auto_open:
            webbrowser.open(out_path.as_uri())

        return out_path


# ------------------------------------------------------------------
# Stats helpers
# ------------------------------------------------------------------

def _compute_stats(
    events: Sequence[AttentionEvent], session: SessionRecord
) -> dict:
    if not events:
        return {
            "total_seconds": 0,
            "focus_pct": 0.0,
            "drift_pct": 0.0,
            "absent_pct": 0.0,
            "longest_focus_streak_s": 0.0,
            "drift_alerts": session.drift_events,
        }

    counts = {s: 0 for s in AttentionState}
    for e in events:
        counts[e.state] += 1

    total = len(events)

    # Estimate duration from timestamps if possible, else from frame count
    if session.ended_at and session.started_at:
        total_seconds = (session.ended_at - session.started_at).total_seconds()
    else:
        total_seconds = (events[-1].timestamp - events[0].timestamp).total_seconds()

    # Longest focus streak (approximate, in seconds)
    seconds_per_frame = _seconds_per_event(events)
    max_streak = 0
    current_streak = 0
    for e in events:
        if e.state == AttentionState.FOCUSED:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return {
        "total_seconds": total_seconds,
        "focus_pct": counts[AttentionState.FOCUSED] / total * 100,
        "drift_pct": counts[AttentionState.DRIFTING] / total * 100,
        "absent_pct": counts[AttentionState.ABSENT] / total * 100,
        "longest_focus_streak_s": max_streak * seconds_per_frame,
        "drift_alerts": session.drift_events,
    }


def _seconds_per_event(events: Sequence[AttentionEvent]) -> float:
    """Average gap between events. Start-up and calibration time are not in the events."""
    if len(events) < 2:
        return 1.0
    return (events[-1].timestamp - events[0].timestamp).total_seconds() / (len(events) - 1)


def _fmt_duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


# ------------------------------------------------------------------
# HTML renderer (charts drawn as SVG, loads nothing from the internet)
# ------------------------------------------------------------------

def _timeline_svg(events: Sequence[AttentionEvent]) -> str:
    """One lane per state, one block per unbroken stretch, elapsed time below."""
    if not events:
        return ""
    seconds_per_event = _seconds_per_event(events)
    left, width, lane = 90, 900, 36
    scale = width / len(events)
    parts = []
    for row, state in enumerate(AttentionState):
        y = row * lane
        parts.append(
            f'<rect x="{left}" y="{y + 4}" width="{width}" height="{lane - 8}" fill="#22252f"/>'
            f'<text x="{left - 10}" y="{y + lane / 2 + 4}" text-anchor="end">{_STATE_LABELS[state]}</text>'
        )
    start = 0
    for state, group in groupby(e.state for e in events):
        length = len(list(group))
        y = list(AttentionState).index(state) * lane
        span = f"{_fmt_duration(start * seconds_per_event)} to {_fmt_duration((start + length) * seconds_per_event)}"
        parts.append(
            f'<rect x="{left + start * scale:.1f}" y="{y + 4}" width="{length * scale:.1f}" '
            f'height="{lane - 8}" fill="{_STATE_COLORS[state]}"><title>{_STATE_LABELS[state]}, {span}</title></rect>'
        )
        start += length
    bottom = lane * len(AttentionState) + 16
    for i in range(5):
        label = _fmt_duration(i / 4 * len(events) * seconds_per_event)
        parts.append(f'<text x="{left + i / 4 * width:.0f}" y="{bottom}" text-anchor="middle">{label}</text>')
    return (
        f'<svg viewBox="0 0 {left + width + 30} {bottom + 8}" width="100%" role="img" '
        f'aria-label="Attention timeline" font-size="12" fill="#aaa">{"".join(parts)}</svg>'
    )


def _distribution_html(stats: dict) -> str:
    shares = zip(AttentionState, (stats["focus_pct"], stats["drift_pct"], stats["absent_pct"]))
    return "".join(
        f'<div class="bar-row"><span>{_STATE_LABELS[state]}</span>'
        f'<div class="bar"><div style="width:{pct:.1f}%;background:{_STATE_COLORS[state]}"></div></div>'
        f"<span>{pct:.1f}%</span></div>"
        for state, pct in shares
    )


def _render_html(
    session: SessionRecord,
    events: Sequence[AttentionEvent],
    stats: dict,
) -> str:
    timeline = _timeline_svg(events)
    distribution = _distribution_html(stats)

    session_start = local_time(session.started_at).strftime("%Y-%m-%d %H:%M:%S")
    total_duration = _fmt_duration(stats["total_seconds"])
    longest_streak = _fmt_duration(stats["longest_focus_streak_s"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Attention Session Report — {session.session_id[:8]}</title>
  <style>
    *{{ box-sizing: border-box; margin:0; padding:0; }}
    body{{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background:#0f1117; color:#e0e0e0; padding:32px 40px; }}
    h1{{ font-size:1.6rem; font-weight:600; color:#fff; margin-bottom:4px; }}
    .subtitle{{ font-size:0.85rem; color:#888; margin-bottom:32px; }}
    .stat-grid{{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
                 gap:16px; margin-bottom:32px; }}
    .stat-card{{ background:#1a1d27; border-radius:10px; padding:18px 20px;
                 border:1px solid #2a2d3a; }}
    .stat-label{{ font-size:0.75rem; color:#888; text-transform:uppercase;
                  letter-spacing:0.05em; margin-bottom:6px; }}
    .stat-value{{ font-size:1.6rem; font-weight:700; color:#fff; }}
    .stat-value.green{{ color:#3CB44B; }}
    .stat-value.blue{{ color:#4578E6; }}
    .stat-value.red{{ color:#E63946; }}
    .chart-wrap{{ background:#1a1d27; border-radius:10px; padding:20px;
                  border:1px solid #2a2d3a; margin-bottom:24px; }}
    .chart-title{{ font-size:0.9rem; font-weight:600; color:#aaa;
                   text-transform:uppercase; letter-spacing:0.06em; margin-bottom:12px; }}
    .bar-row{{ display:grid; grid-template-columns:80px 1fr 60px; gap:10px;
               align-items:center; font-size:0.85rem; margin:8px 0; }}
    .bar{{ background:#22252f; height:16px; }}
    .bar div{{ height:100%; }}
    .privacy-note{{ font-size:0.75rem; color:#555; margin-top:32px; text-align:center; }}
    .privacy-note span{{ color:#777; }}
  </style>
</head>
<body>
  <h1>Attention Session Report</h1>
  <div class="subtitle">Session {session.session_id[:8]} &bull; {session_start} &bull; User: {escape(session.user_id)}</div>

  <div class="stat-grid">
    <div class="stat-card">
      <div class="stat-label">Total Duration</div>
      <div class="stat-value">{total_duration}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Focus Time</div>
      <div class="stat-value green">{stats["focus_pct"]:.1f}%</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Drift Time</div>
      <div class="stat-value blue">{stats["drift_pct"]:.1f}%</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Absent</div>
      <div class="stat-value red">{stats["absent_pct"]:.1f}%</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Longest Focus Streak</div>
      <div class="stat-value">{longest_streak}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Drift Alerts</div>
      <div class="stat-value">{stats["drift_alerts"]}</div>
    </div>
  </div>

  <div class="chart-wrap">
    <div class="chart-title">Attention Timeline</div>
    {timeline}
  </div>

  <div class="chart-wrap">
    <div class="chart-title">State Distribution</div>
    {distribution}
  </div>

  <div class="privacy-note">
    <span>Privacy, from reading the code:</span> no camera picture is written to disk.
    The name you gave, times, labels and a score per label are stored on this machine, with the session totals.
    Head angles and eye positions are stored only with <code>--collect</code>, in a CSV file.
  </div>

</body>
</html>"""
