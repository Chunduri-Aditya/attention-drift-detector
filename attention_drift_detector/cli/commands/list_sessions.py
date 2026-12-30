"""
`sessions` CLI command — prints a table of past attention sessions from SQLite,
or deletes one of them.
"""
from __future__ import annotations

from argparse import Namespace


def list_sessions(args: Namespace) -> None:
    from ...common.clock import local_time
    from ...session.session_db import SessionDB

    db = SessionDB()
    if args.delete is not None:
        _delete(db, args.delete, ask=not args.yes)
        return

    sessions = db.list_sessions(user_id=args.user_id, limit=args.limit)

    if not sessions:
        print("No sessions found.")
        return

    # ── header ────────────────────────────────────────────────────────────────
    col_w = [8, 14, 24, 8, 7, 8]
    headers = ["ID", "User", "Started", "Dur(m)", "Focus%", "Alerts"]
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, col_w))
    print("\n" + header_line)
    print("─" * len(header_line))

    # ── rows ──────────────────────────────────────────────────────────────────
    for s in sessions:
        short_id = s.session_id[:8]

        started = local_time(s.started_at).strftime("%Y-%m-%d %H:%M") if s.started_at else "—"

        if s.ended_at and s.started_at:
            dur_s = (s.ended_at - s.started_at).total_seconds()
            dur_str = f"{dur_s / 60:.1f}"
        else:
            dur_str = "—"

        focus_str = f"{s.focus_ratio * 100:.0f}%" if s.focus_ratio is not None else "—"
        alerts_str = str(s.drift_events) if s.drift_events is not None else "—"

        row = [short_id, s.user_id or "—", started, dur_str, focus_str, alerts_str]
        print("  ".join(v.ljust(w) for v, w in zip(row, col_w)))

    print(f"\n{len(sessions)} session(s) shown.\n")


def _delete(db, wanted: str, ask: bool) -> None:
    from ...common.clock import local_time
    from ...session.deletion import delete_session_everything, session_files

    # The list shows the first 8 characters of an ID, so these must be enough here.
    found = [s for s in db.list_sessions(limit=-1) if len(wanted) >= 8 and s.session_id.startswith(wanted)]
    if len(found) != 1:
        print(f"No session, or more than one, has the ID {wanted}. Use the ID that `sessions` shows.")
        raise SystemExit(1)

    session = found[0]
    print(f"Session {session.session_id[:8]} of {session.user_id}, started {local_time(session.started_at):%Y-%m-%d %H:%M}.")
    for file in session_files(session.session_id):
        print(f"  with {file}")
    if ask and input("Delete it for good? Type yes: ").strip().lower() != "yes":
        print("Nothing was deleted.")
        return

    delete_session_everything(session.session_id, db)
    print("Deleted. Older trends pages (analytics_*.html) in the reports folder can still name its ID and focus.")
