"""
Compare what the detector said with what the drawn person really did, and judge it.

    python -m samples.compare_with_script

Reads the newest session (scripts/demo.sh points ATTENTION_DATA_DIR at its own
folder first). The detector stores one label per second.
"""
from __future__ import annotations

from collections import Counter

from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent
from samples.make_sample_clip import SCRIPT

CALIBRATION_SECONDS = 5  # the first seconds of the clip are used to learn the resting pose


def expected_state(action: str) -> AttentionState:
    if action == "leaves the desk":
        return AttentionState.ABSENT
    return AttentionState.FOCUSED if action == "looks at the screen" else AttentionState.DRIFTING


def compare(events: list[AttentionEvent]) -> list[tuple[str, str, AttentionState, Counter]]:
    """One row per step of the script: (time span, action, expected label, labels given)."""
    rows, start = [], 0
    for seconds, action, _pitch, _yaw in SCRIPT:
        end = start + int(seconds)
        first = max(0, start - CALIBRATION_SECONDS)
        given = Counter(e.state for e in events[first : max(0, end - CALIBRATION_SECONDS)])
        rows.append((f"{max(start, CALIBRATION_SECONDS):>2} to {end:>2} s", action, expected_state(action), given))
        start = end
    return rows


def verdict(rows: list[tuple[str, str, AttentionState, Counter]], nudges: int) -> list[str]:
    """
    What went wrong, or an empty list. Each step may have one late second, because a
    label is a vote over the last second. Only the 8 seconds on the phone earn a reminder.
    """
    problems = [
        f"{span}, {action}: {expected.value} in only {given[expected]} of {sum(given.values())} seconds"
        for span, action, expected, given in rows
        if given[expected] < max(1, sum(given.values()) - 1)
    ]
    if nudges != 1:
        problems.append(f"reminders: 1 expected, {nudges} came")
    return problems


def main() -> None:
    from attention_drift_detector.session.session_db import SessionDB

    db = SessionDB()
    session = db.list_sessions(limit=1)[0]
    rows = compare(db.get_events(session.session_id))

    print(f"\n{'Clip time':<12}{'The drawn person':<25}{'Should be':<11}The tool said, second by second")
    for span, action, expected, given in rows:
        said = ", ".join(f"{state.value} {n}" for state, n in given.most_common())
        print(f"{span:<12}{action:<25}{expected.value:<11}{said}")
    right = sum(given[expected] for _, _, expected, given in rows)
    total = sum(sum(given.values()) for *_, given in rows)
    print(f"\nSame label in {right} of {total} seconds. Reminders sent: {session.drift_events}.")
    print("Labels change about half a second late, because each one is a vote over the last second.")

    problems = verdict(rows, session.drift_events)
    if problems:
        print("\nDEMO_FAILED\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("\nDEMO_OK: every step got the right label, with at most one late second, and one reminder came.")


if __name__ == "__main__":
    main()
