"""
Run the program on the drawn clip, and say what the drawn person does as it happens.

    python -m samples.narrate realtime --video samples/drawn_person.mp4 --quiet

Everything after "narrate" is the normal command and goes to the normal program.
This file only adds the lines with a clip time, and the word REMINDER.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

from attention_drift_detector.alerts import nudge_system
from attention_drift_detector.capture.webcam_capture import WebcamCapture
from attention_drift_detector.cli import main
from samples.make_sample_clip import SCRIPT

clip_second = 0.0  # where the clip is now


def narrated(pictures: Iterable, fps: float) -> Iterator:
    """Passes the pictures on. Prints each step of the script when its first picture comes."""
    global clip_second
    steps, start = {}, 0.0
    for seconds, action, _pitch, _yaw in SCRIPT:
        steps[int(start * fps)] = f"{start:>3.0f} s: {action}"
        start += seconds
    for number, picture in enumerate(pictures):
        clip_second = number / fps
        if number in steps:
            print(steps[number], flush=True)
        yield picture


if __name__ == "__main__":
    real_frames, real_nudge = WebcamCapture.frames, nudge_system.send_nudge

    def nudge() -> None:
        print(f"{clip_second:>3.0f} s: REMINDER ", end="")
        real_nudge()

    WebcamCapture.frames = lambda self: narrated(real_frames(self), self.fps)
    nudge_system.send_nudge = nudge
    main.app()
