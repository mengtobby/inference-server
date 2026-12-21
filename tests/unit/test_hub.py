import json
import re

import pytest

from forkserve.model import hub


def test_revision_is_pinned_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", hub.MODEL_REVISION)


def test_env_directory_and_missing(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.MODEL_DIR_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="config.json"):
        hub.resolve_model_dir()
    for name in hub.REQUIRED_FILES:
        (tmp_path / name).touch()
    assert hub.resolve_model_dir() == tmp_path


def test_download_and_failure(tmp_path, monkeypatch):
    monkeypatch.delenv(hub.MODEL_DIR_ENV, raising=False)
    calls = []

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", download)
    with pytest.raises(ValueError, match="model.safetensors"):
        hub.resolve_model_dir(local_only=True)  # partial snapshot is rejected
    calls.clear()
    for name in hub.REQUIRED_FILES:
        (tmp_path / name).touch()
    assert hub.resolve_model_dir(local_only=True) == tmp_path
    assert calls == [
        (
            (hub.MODEL_ID,),
            {
                "revision": hub.MODEL_REVISION,
                "allow_patterns": list(hub.REQUIRED_FILES),
                "local_files_only": True,
            },
        )
    ]

    def fail(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(hub, "snapshot_download", fail)
    with pytest.raises(RuntimeError, match=hub.MODEL_DIR_ENV):
        hub.resolve_model_dir()


@pytest.mark.parametrize("value, expected", [(7, (7,)), ([7, 8], (7, 8))])
def test_stop_ids(tmp_path, value, expected):
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": value}))
    assert hub.load_stop_ids(tmp_path) == expected


@pytest.mark.parametrize("value", [None, "7", [7, "8"], True, []])
def test_invalid_stop_ids(tmp_path, value):
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": value}))
    with pytest.raises(ValueError, match="eos_token_id"):
        hub.load_stop_ids(tmp_path)
