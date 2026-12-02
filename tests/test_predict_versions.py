"""Which model version the API serves.

Version selection used to sort names and take the last one, so `resnet18-demo`
beat `resnet18-20261202-0220` ("d" > "2") and the synthetic demo model shadowed
every real export -- the API served predictions from synthetic textures while
reporting itself live. These tests pin the ordering so that cannot come back.

Nothing here imports torch: selection must stay usable without a training
environment, which is the whole point of the boundary in crac/model/predict.py.
"""

import json

import pytest

from crac import config
from crac.model import predict


def make_version(root, name, trained_at=None):
    """A version folder that available_versions() will recognise."""
    out = root / name
    out.mkdir(parents=True)
    (out / "weights.pt").write_bytes(b"not real weights")
    if trained_at is not None:
        (out / "hyperparameters.json").write_text(json.dumps({"trained_at": trained_at}))
    return out


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    return tmp_path


def test_latest_version_prefers_newest_training_not_last_name(models_dir):
    # The exact case that broke: the demo folder sorts last alphabetically.
    make_version(models_dir, "resnet18-demo", "2026-11-22T22:09:39")
    make_version(models_dir, "resnet18-20261202-0220", "2026-12-02T02:23:32")

    assert predict.latest_version() == "resnet18-20261202-0220"


def test_a_real_export_outranks_a_folder_with_no_trained_at(models_dir):
    # A hand-assembled folder cannot say when it was made, so it must not
    # outrank an export that can -- whatever its name sorts like.
    make_version(models_dir, "zzz-handmade")
    make_version(models_dir, "aaa-exported", "2026-12-02T02:23:32")

    assert predict.latest_version() == "aaa-exported"


def test_versions_without_trained_at_fall_back_to_mtime(models_dir):
    older = make_version(models_dir, "b-older")
    newer = make_version(models_dir, "a-newer")
    import os
    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newer, (2_000_000, 2_000_000))

    assert predict.latest_version() == "a-newer"


def test_available_versions_needs_weights(models_dir):
    make_version(models_dir, "complete", "2026-12-02T02:23:32")
    (models_dir / "no-weights").mkdir()
    (models_dir / "no-weights" / "metrics.json").write_text("{}")

    assert predict.available_versions() == ["complete"]


def test_no_models_is_a_valid_answer(models_dir):
    assert predict.available_versions() == []
    assert predict.latest_version() is None


def test_missing_models_dir_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "nope")
    assert predict.available_versions() == []
    assert predict.latest_version() is None


def test_corrupt_hyperparameters_does_not_crash_selection(models_dir):
    bad = make_version(models_dir, "corrupt")
    (bad / "hyperparameters.json").write_text("{ not json")
    make_version(models_dir, "good", "2026-12-02T02:23:32")

    assert predict.latest_version() == "good"
