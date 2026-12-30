"""
`score` CLI command — compares the labels for a recording with marks made by a person.
"""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path


def score(args: Namespace) -> None:
    from ...pipelines.realtime_pipeline import run_realtime_pipeline
    from ...session.scoring import compare, read_marks, summary

    try:
        marks = read_marks(Path(args.marks))
    except (OSError, ValueError) as problem:
        print(f"Can not use {args.marks}: {problem}")
        raise SystemExit(1) from None

    labels = []
    run_realtime_pipeline(
        video_path=args.video,
        calibrate=not args.no_calibrate,
        calibration_seconds=args.calibration_seconds,
        show_preview=False,
        save_session=False,
        quiet=True,
        on_second=lambda second, state: labels.append((second, state)),
    )
    print("\n" + summary(*compare(marks, labels)))
