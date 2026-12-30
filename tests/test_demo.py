"""The demo judges itself, and tells the story of the clip while it plays."""
from collections import Counter

import pytest

from attention_drift_detector.common.enums import AttentionState
from samples.compare_with_script import verdict
from samples import narrate
from samples.narrate import narrated

FOCUSED, DRIFTING = AttentionState.FOCUSED, AttentionState.DRIFTING
SCREEN = ("14 to 20 s", "looks at the screen", FOCUSED, Counter({FOCUSED: 5, DRIFTING: 1}))
PHONE = ("20 to 28 s", "looks down at a phone", DRIFTING, Counter({DRIFTING: 7, FOCUSED: 1}))


def test_one_late_second_per_step_and_one_reminder_is_a_pass():
    assert verdict([SCREEN, PHONE], nudges=1) == []


@pytest.mark.parametrize("given", [Counter({FOCUSED: 6, DRIFTING: 2}), Counter()])
def test_a_wrong_or_missing_step_is_named(given):
    problems = verdict([SCREEN, (*PHONE[:3], given)], nudges=1)

    assert len(problems) == 1
    assert "20 to 28 s" in problems[0] and "looks down at a phone" in problems[0]


@pytest.mark.parametrize("nudges", [0, 2])
def test_no_reminder_or_too_many_is_a_failure(nudges):
    assert verdict([SCREEN, PHONE], nudges) == [f"reminders: 1 expected, {nudges} came"]


def test_each_step_is_announced_when_its_first_picture_comes(capsys):
    pictures = narrated(range(45 * 10), fps=10)

    assert [next(pictures) for _ in range(120)][-1] == 119
    assert "12 s" not in capsys.readouterr().out
    next(pictures)
    assert capsys.readouterr().out == " 12 s: glances to the side\n"
    assert narrate.clip_second == 12.0  # goes in front of a reminder
    assert len(list(pictures)) == 450 - 121
    assert " 20 s: looks down at a phone\n" in capsys.readouterr().out
