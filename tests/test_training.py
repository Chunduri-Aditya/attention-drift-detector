"""The way from --collect to --use-ml, on made-up numbers. It says nothing about how good a model is."""
import csv
import json
import random
from datetime import datetime

import pytest

from attention_drift_detector.common.enums import AttentionState
from attention_drift_detector.common.types import AttentionEvent, FrameFeatures
from attention_drift_detector.models.mlp_classifier import MLAttentionClassifier
from attention_drift_detector.models.trainer import load_csvs, train
from attention_drift_detector.session.data_collector import DataCollector

NOW = datetime(2026, 1, 1)
FOCUSED, DRIFTING, ABSENT = AttentionState.FOCUSED, AttentionState.DRIFTING, AttentionState.ABSENT


def _features(state: AttentionState, noise: random.Random) -> FrameFeatures:
    if state is ABSENT:
        return FrameFeatures(NOW, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), False, 0.0)
    yaw = noise.gauss(35 if state is DRIFTING else 0, 2)
    return FrameFeatures(NOW, (noise.gauss(0, 2), yaw, 0.0), (0.0, 0.0, 1.0), False, 1.0)


def _collect(folder, *states: AttentionState, rows: int = 30, name: str = "11111111-session"):
    collector, noise = DataCollector(name, output_dir=folder), random.Random(1)
    for state in states:
        for _ in range(rows):
            collector.record(_features(state, noise), AttentionEvent(NOW, state, 0.8))
    return collector.close()


def _change_versions(file, version: str | None) -> None:
    """Make a collected file look like one from another version of the program (None: before there was a number)."""
    with file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["feature_version"] = version
        if version is None:
            del row["feature_version"]
    with file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_every_collected_row_names_its_session(tmp_path):
    with _collect(tmp_path, FOCUSED, rows=2).open(newline="", encoding="utf-8") as handle:
        assert [row["session_id"] for row in csv.DictReader(handle)] == ["11111111-session"] * 2


def test_a_trained_model_is_used_and_names_the_right_label(tmp_path, capsys):
    _collect(tmp_path, FOCUSED, ABSENT)  # no drifting rows: the second class the model knows is "absent"
    model = tmp_path / "models" / "attention_model.joblib"

    train(str(tmp_path), model)

    classifier = MLAttentionClassifier.load(model)
    away = classifier.predict(_features(ABSENT, random.Random(2)))
    assert away.state is ABSENT
    assert away.confidence > 0.9
    out = capsys.readouterr().out
    assert "drifting" in out  # listed in the report with no rows
    assert "copies the rules" in out


def test_few_rows_are_warned_about_with_their_number(tmp_path, capsys):
    _collect(tmp_path, FOCUSED, DRIFTING, rows=12)

    train(str(tmp_path), tmp_path / "model.joblib")

    assert "Only 24 samples" in capsys.readouterr().out


def test_rows_with_gaps_or_unknown_labels_are_left_out(tmp_path):
    file = _collect(tmp_path, FOCUSED, DRIFTING, rows=2)
    lines = file.read_text(encoding="utf-8").splitlines()
    lines.append(lines[1].replace("focused", "asleep"))
    lines.append(lines[1].replace("1.0,focused", ",focused"))
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    X, y = load_csvs(str(file))

    assert X.shape == (4, 8)
    assert y.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("version", [None, "1"])
def test_files_from_before_the_angles_were_fixed_are_not_trained_on(tmp_path, capsys, version):
    old = _collect(tmp_path, DRIFTING, rows=2, name="22222222-session")
    _change_versions(old, version)
    _collect(tmp_path, FOCUSED, rows=2)

    _, y = load_csvs(str(tmp_path))

    assert y.tolist() == [0, 0]
    assert f"Skipped {old.name}" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="No usable rows"):
        load_csvs(str(old))


@pytest.mark.parametrize("version", [None, 1])
def test_an_older_model_is_refused_with_the_reason(tmp_path, capsys, version):
    _collect(tmp_path, FOCUSED, DRIFTING)
    model = tmp_path / "model.joblib"
    train(str(tmp_path), model)
    assert MLAttentionClassifier.load(model) is not None

    facts = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    facts["feature_version"] = version
    model.with_suffix(".json").write_text(json.dumps(facts), encoding="utf-8")

    assert MLAttentionClassifier.load(model) is None
    assert "older way of measuring head and eyes" in capsys.readouterr().out


def test_no_model_or_no_facts_about_it_falls_back_with_the_reason(tmp_path, capsys):
    assert MLAttentionClassifier.load(tmp_path / "missing.joblib") is None
    assert "no trained model" in capsys.readouterr().out

    (tmp_path / "bare.joblib").write_bytes(b"not looked at")
    assert MLAttentionClassifier.load(tmp_path / "bare.joblib") is None
    assert "older way of measuring head and eyes" in capsys.readouterr().out


@pytest.mark.parametrize("damaged", [b"{broken", b"", b"\xff\xfe", b"[]"])
def test_damaged_facts_about_a_model_fall_back_with_the_reason(tmp_path, capsys, damaged):
    model = tmp_path / "model.joblib"
    model.write_bytes(b"not looked at")
    model.with_suffix(".json").write_bytes(damaged)

    assert MLAttentionClassifier.load(model) is None

    out = capsys.readouterr().out
    assert "model.json" in out and "using rule-based" in out
