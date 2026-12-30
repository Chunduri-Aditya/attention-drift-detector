"""
What does the program miss? A drawing, not people.

    .venv/bin/python docs/showcase/blind_spots.py     (from the project folder, takes a few minutes)

Each case is a short clip of the drawn head: 5 seconds of learning, 4 seconds
looking at the screen, then the case itself, then 2 seconds back at the screen.
The clip goes through the real pipeline. Clips are written to the temporary
folder, nothing goes into your own sessions and no pop-up is shown.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from attention_drift_detector.alerts import notifier
from attention_drift_detector.capture import webcam_capture
from attention_drift_detector.pipelines import realtime_pipeline
from attention_drift_detector.session.session_db import SessionDB
from samples.make_sample_clip import VERTICES, H, W, _project, draw, rotation

LEARN, SCREEN, BACK = 5, 4, 2  # seconds
WALL = (196, 190, 180)
MIDDLE = (0.0, 0.0)


@dataclass(frozen=True)
class Case:
    name: str
    steps: list[tuple[float, float | None, float]]  # (seconds, tilt, turn) in degrees; tilt None = nobody there
    should_be: str | None  # label for the last step; None = in between, not judged
    pupil: tuple[float, float] = MIDDLE
    change: Callable[[np.ndarray], np.ndarray] = lambda picture: picture
    fps: int = 30


@dataclass(frozen=True)
class Result:
    at_the_screen: str
    then: str
    reminders: int


@lru_cache(maxsize=400)
def _picture(tilt: float | None, turn: float, pupil: tuple[float, float]) -> np.ndarray:
    return draw(tilt, turn, pupil)


def _pictures(case: Case):
    """The head sways a little all the time, as in the sample clip, and moves in 0.4 seconds."""
    steps = [(LEARN + SCREEN, 0, 0, MIDDLE), *((*step, case.pupil) for step in case.steps), (BACK, 0, 0, MIDDLE)]
    before = (0, 0)
    for seconds, tilt, turn, pupil in steps:
        for n in range(int(seconds * case.fps)):
            t = n / case.fps
            if tilt is None:
                yield _picture(None, 0.0, MIDDLE)
                continue
            ease = min(1.0, t / 0.4)
            sway = np.sin(np.pi * (t % 2))
            yield _picture(
                round(before[0] + (tilt - before[0]) * ease + 1.5 * sway, 2),
                round(before[1] + (turn - before[1]) * ease + 2.0 * sway, 2),
                pupil,
            )
        before = (tilt or 0, turn)


def _most(events) -> str:
    return Counter(e.state.value for e in events).most_common(1)[0][0] if events else "learning"


def run_case(case: Case, folder: Path) -> Result:
    name = "".join(letter if letter.isalnum() else "-" for letter in case.name)
    clip = folder / f"{name}.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), case.fps, (W, H))
    for picture in _pictures(case):
        writer.write(case.change(picture))
    writer.release()

    db = SessionDB(folder / f"{name}.db")
    with (
        patch.object(realtime_pipeline, "SessionDB", lambda: db),
        patch.object(webcam_capture.time, "sleep", lambda _s: None),  # do not wait for real time
        patch.object(notifier, "_SYSTEM", "no pop-up"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        realtime_pipeline.run_realtime_pipeline(
            video_path=str(clip), calibration_seconds=LEARN, show_preview=False, generate_report=False
        )
    session = db.list_sessions()[0]
    # One label per second, counted from the end, because learning takes longer when no face is found.
    events = db.get_events(session.session_id)
    last = int(case.steps[-1][0])
    before = int(sum(step[0] for step in case.steps)) + BACK
    return Result(_most(events[:-before]), _most(events[-(last + BACK) : -BACK]), session.drift_events)


def judge(case: Case, result: Result) -> str:
    if case.should_be is None:
        return "-"
    seconds = case.steps[-1][0]
    too_short_to_show = seconds <= 2  # a label is a vote over the last second
    labels_right = result.at_the_screen == "focused" and (too_short_to_show or result.then == case.should_be)
    if case.should_be == "drifting" and seconds == 5:  # "after about 5 seconds": both are fine
        return "yes" if labels_right else "MISS"
    due = int(case.should_be == "drifting" and seconds > 5)
    return "yes" if labels_right and result.reminders == due else "MISS"


def moved(size: float = 1.0, right: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    """The picture shrunk around its middle, then shifted by a share of the picture's width."""
    matrix = np.float32([[size, 0, W / 2 * (1 - size) + right * W], [0, size, H / 2 * (1 - size)]])
    return lambda picture: cv2.warpAffine(picture, matrix, (W, H), flags=cv2.INTER_AREA, borderValue=WALL)


def light(share: float, contrast: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    return lambda picture: np.clip(((picture - 128.0) * contrast + 128.0) * share, 0, 255).astype(np.uint8)


def groups() -> list[tuple[str, list[Case]]]:
    outline = _project(VERTICES, rotation(0, 0))[0][:, 0]
    face = (outline.max() - outline.min()) / W  # share of the picture's width

    def phone(name: str, **options) -> Case:
        return Case(name, [(8, -38, 0)], "drifting", **options)

    def eyes(name: str, right: float, down: float, should_be: str | None = "drifting") -> Case:
        return Case(name, [(8, 0, 0)], should_be, pupil=(right, down))

    def angles(way: str, tilt: int, turn: int, degrees: list[int]) -> list[Case]:
        judged = {10: "focused", 15: None}
        return [Case(f"{way} {d} degrees", [(8, tilt * d, turn * d)], judged.get(d, "drifting")) for d in degrees]

    return [
        ("Head tilted down for 8 seconds", angles("down", -1, 0, [10, 15, 20, 30, 45, 60, 75])),
        ("Head tilted up for 8 seconds", angles("up", 1, 0, [10, 15, 20, 45, 70])),
        ("Head turned to the side for 8 seconds", angles("side", 0, 1, [10, 15, 20, 45, 60, 80])),
        ("Head still, only the eyes move, for 8 seconds", [
            eyes("a third of the way to the side", 0.33, 0, None),
            eyes("half way to the side", 0.5, 0),
            eyes("into the corner", 1, 0),
            eyes("up", 0, -1),
            eyes("down", 0, 1),
            eyes("into the lower left corner", -1, 1),
            eyes("into the lower right corner", 1, 1),
        ]),
        ("Looks down at a phone for 8 seconds, in a worse picture", [
            *(phone(f"face fills {face * s:.0%} of the width", change=moved(s)) for s in (1, 0.5, 0.35, 0.25, 0.15)),
            phone("face near the edge, whole", change=moved(right=0.3)),
            phone("face half outside the picture", change=moved(right=0.5)),
            *(phone(f"light down to {share:.0%}", change=light(share)) for share in (0.5, 0.25, 0.1, 0.05)),
            *(phone(f"contrast down to {share:.0%}", change=light(1, share)) for share in (0.5, 0.25, 0.1)),
            phone("15 pictures a second", fps=15),
            phone("8 pictures a second", fps=8),
        ]),
        ("Looks 38 degrees to the side, for how long?", [
            Case(f"{seconds} second{'s' * (seconds > 1)}", [(seconds, 0, 38)], "drifting") for seconds in (1, 2, 3, 4, 5, 6, 8, 10)
        ]),
        ("Leaves the desk for 8 seconds", [
            Case("gets up from looking at the screen", [(8, None, 0)], "absent"),
            Case("looks down for 2 seconds, then gets up", [(2, -38, 0), (8, None, 0)], "absent"),
        ]),
    ]  # fmt: skip


def main() -> None:
    folder = Path(tempfile.mkdtemp(prefix="blind-spots-"))
    print("Blind spots, measured on a drawing, not people.")
    print("Up to 10 degrees counts as looking at the screen, 20 and more as looking away. In between is not judged.")
    print("A reminder is due when the drift lasts longer than 5 seconds. A label is a vote over the last second,")
    print("so a glance of 1 or 2 seconds may not show in it. There only the reminder is judged.")
    print('"Learning" means that no face was found often enough to finish the 5 seconds of learning in time.')
    judged = Counter()
    for title, cases in groups():
        print(f"\n{title}")
        print(f"  {'':<40}{'before':<11}{'then':<11}{'should be':<11}{'reminders':<11}as it should be")
        for case in cases:
            result = run_case(case, folder)
            right = judge(case, result)
            judged[right] += 1
            print(
                f"  {case.name:<40}{result.at_the_screen:<11}{result.then:<11}{case.should_be or 'either':<11}"
                f"{result.reminders:<11}{right}",
                flush=True,
            )
    print(f"\n{judged['yes']} cases as they should be, {judged['MISS']} misses, {judged['-']} not judged.")
    print("The cases were picked to find limits, so these counts say nothing about how often it is right in daily use.")
    print("A dark drawing is only darker. A real camera adds noise in the dark, which was not tested.")


if __name__ == "__main__":
    main()
