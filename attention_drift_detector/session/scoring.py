"""
Compare the program's labels with marks that a person made for the same recording.

The marks are a CSV file with the header start,end,state. Start and end are seconds
of the recording, state is focused, drifting or absent. Time without a mark is not judged.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from ..common.enums import AttentionState

Mark = tuple[float, float, AttentionState]  # start, end, state


def read_marks(path: Path) -> list[Mark]:
    """Raises ValueError with the line number when a line can not be used."""
    marks: list[Mark] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:  # Excel puts a mark at the start of the file
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["start", "end", "state"]:
            raise ValueError("the first line must be: start,end,state")
        for row in reader:
            try:
                start, end, state = float(row["start"]), float(row["end"]), AttentionState(row["state"].strip())
            except (ValueError, TypeError, AttributeError):
                raise ValueError(
                    f"line {reader.line_num}: needs two numbers of seconds and one of focused, drifting, absent"
                ) from None
            if end <= start:
                raise ValueError(f"line {reader.line_num}: the end must come after the start")
            if marks and start < marks[-1][1]:
                raise ValueError(f"line {reader.line_num}: starts before the line above it ends")
            marks.append((start, end, state))
    if not marks:
        raise ValueError("there are no marks in the file")
    return marks


def compare(
    marks: list[Mark], labels: list[tuple[float, AttentionState]]
) -> tuple[Counter[tuple[AttentionState, AttentionState]], int]:
    """How often each (marked, said) pair came, and the number of labels without a mark."""
    counts: Counter[tuple[AttentionState, AttentionState]] = Counter()
    unmarked = 0
    for second, said in labels:
        marked = next((state for start, end, state in marks if start <= second < end), None)
        if marked is None:
            unmarked += 1
        else:
            counts[marked, said] += 1
    return counts, unmarked


def _share(right: int, total: int) -> str:
    return f"{right} of {total} ({right / total:.0%})"


def summary(counts: Counter[tuple[AttentionState, AttentionState]], unmarked: int) -> str:
    states = list(AttentionState)
    marked = {state: sum(counts[state, said] for said in states) for state in states}
    total = sum(marked.values())
    if total == 0:
        return "None of the labels falls into a mark. The seconds of learning at the start get no label."

    lines = [f"{'':<12}The program said", f"{'Marked as':<12}" + "".join(f"{s.value:<10}" for s in states) + "same label"]
    for state in states:
        row = f"{state.value:<12}" + "".join(f"{counts[state, said]:<10}" for said in states)
        lines.append(row + (_share(counts[state, state], marked[state]) if marked[state] else "never marked"))
    right = sum(counts[state, state] for state in states)
    usual = max(states, key=marked.__getitem__)
    return "\n".join([
        *lines,
        f"\nSame label in {right} of {total} marked seconds ({right / total:.0%}). {unmarked} seconds had no mark.",
        f"Always saying {usual.value} would match {marked[usual]} of {total}, so compare with that.",
        "A label is a vote over the last second, so the first second after each change can count as wrong.",
    ])  # fmt: skip
