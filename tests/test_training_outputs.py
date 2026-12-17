"""Output safety does not require the optional learning libraries."""
import click
import pytest

from train_rl import prepare_output_dir


def test_overwrite_preserves_unrelated_files_and_subdirectories(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "model.zip").write_bytes(b"old model")
    (output / "notes.txt").write_text("keep")
    (output / "data").mkdir()
    with pytest.raises(click.UsageError, match="unrelated"):
        prepare_output_dir(output, overwrite=True)
    assert (output / "model.zip").read_bytes() == b"old model"
    assert (output / "notes.txt").read_text() == "keep"
    assert (output / "data").is_dir()


def test_overwrite_replaces_only_training_artifacts(tmp_path):
    output = tmp_path / "run"
    prepare_output_dir(output)
    for name in ("model.zip", "training.json", "monitor.csv"):
        (output / name).write_text("old")
    with pytest.raises(click.UsageError, match="already exists"):
        prepare_output_dir(output)
    prepare_output_dir(output, overwrite=True)
    assert list(output.iterdir()) == []
