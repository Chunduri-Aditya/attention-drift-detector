"""The score command: labels against marks made by hand. Tested on the drawn clip, whose script is known."""
import sys
from pathlib import Path

import pytest

from attention_drift_detector.alerts import nudge_system
from attention_drift_detector.cli import main
from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.session.scoring import compare, read_marks
from samples.compare_with_script import expected_state
from samples.make_sample_clip import SCRIPT

FOCUSED, DRIFTING, ABSENT = AttentionState.FOCUSED, AttentionState.DRIFTING, AttentionState.ABSENT
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
MARKS = SAMPLES / "drawn_person_marks.csv"


def _score(monkeypatch, marks) -> None:
    command = ["score", "--marks", str(marks), "--video", str(SAMPLES / "drawn_person.mp4"), "--calibration-seconds", "5"]
    monkeypatch.setattr(sys, "argv", ["attention-drift-detector", *command])
    main.app()


def test_the_sample_marks_are_the_script_of_the_clip():
    start, wanted = 0.0, []
    for seconds, action, _pitch, _yaw in SCRIPT:
        wanted.append((start, start + seconds, expected_state(action)))
        start += seconds

    assert read_marks(MARKS) == wanted


def test_the_drawn_clip_against_its_script(monkeypatch, capsys):
    monkeypatch.setattr(nudge_system, "send_nudge", lambda: pytest.fail("a pop-up for an old recording"))

    _score(monkeypatch, MARKS)

    out = capsys.readouterr().out
    assert "Same label in 34 of 40 marked seconds (85%)" in out
    assert "alerts=1" in out  # counted, but not shown
    rows = [line.split() for line in out.splitlines()]
    #        marked     said: focused drifting absent, agreement
    assert ["focused", "22", "2", "1", "22", "of", "25", "(88%)"] in rows
    assert ["drifting", "2", "8", "0", "8", "of", "10", "(80%)"] in rows
    assert ["absent", "1", "0", "4", "4", "of", "5", "(80%)"] in rows
    assert "Always saying focused would match 25 of 40" in out


def test_seconds_without_a_mark_are_counted_apart():
    marks = [(0.0, 2.0, FOCUSED), (3.0, 4.0, DRIFTING)]
    labels = [(0.0, FOCUSED), (1.0, DRIFTING), (2.0, FOCUSED), (3.0, DRIFTING), (4.0, ABSENT)]

    counts, unmarked = compare(marks, labels)

    assert counts == {(FOCUSED, FOCUSED): 1, (FOCUSED, DRIFTING): 1, (DRIFTING, DRIFTING): 1}
    assert unmarked == 2


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("start,end,state\n0,5,asleep\n", "line 2"),
        ("start,end,state\n0,5,focused\n5,x,absent\n", "line 3"),
        ("start,end,state\n5,5,focused\n", "line 2"),
        ("start,end,state\n0,5,focused\n4,6,absent\n", "line 3"),
        ("from,to,label\n0,5,focused\n", "start,end,state"),
        ("start,end,state\n", "no marks"),
    ],
)
def test_a_mistake_in_the_marks_is_named(tmp_path, monkeypatch, capsys, text, problem):
    marks = tmp_path / "marks.csv"
    marks.write_text(text, encoding="utf-8")

    with pytest.raises(SystemExit) as stop:
        _score(monkeypatch, marks)

    assert stop.value.code == 1
    assert problem in capsys.readouterr().out
