import json
import os

from astro_console import settings_store

SETTINGS = {"tractor": "test", "nozzles": [{"id": 1, "x": 0.0, "w": 640.0}], "lines": [{"camera": 0, "y_ratio": 0.5}]}


def test_missing_file_means_factory(tmp_path):
    assert settings_store.load(str(tmp_path / "none.json")) == (None, "")
    assert settings_store.load("") == (None, "")


def test_save_then_load(tmp_path):
    path = str(tmp_path / "cfg" / "rua.json")  # folder is created
    settings_store.save(path, SETTINGS)
    data, warning = settings_store.load(path)
    assert warning == ""
    assert data["nozzles"] == SETTINGS["nozzles"]
    assert data["version"] == settings_store.VERSION
    assert os.listdir(tmp_path / "cfg") == ["rua.json"]  # no temp file left


def test_save_overwrites(tmp_path):
    path = str(tmp_path / "rua.json")
    settings_store.save(path, SETTINGS)
    settings_store.save(path, {**SETTINGS, "tractor": "new"})
    assert settings_store.load(path)[0]["tractor"] == "new"


def test_broken_or_old_file_gives_warning(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    data, warning = settings_store.load(str(broken))
    assert data is None and "cannot read" in warning

    old = tmp_path / "old.json"
    old.write_text(json.dumps({**SETTINGS, "version": 99}))
    data, warning = settings_store.load(str(old))
    assert data is None and "version" in warning


def test_reset_keeps_backup(tmp_path):
    path = str(tmp_path / "rua.json")
    settings_store.save(path, SETTINGS)
    settings_store.reset(path)
    assert settings_store.load(path) == (None, "")
    assert json.loads((tmp_path / "rua.json.bak").read_text())["tractor"] == "test"
    settings_store.reset(path)  # nothing saved: no error
