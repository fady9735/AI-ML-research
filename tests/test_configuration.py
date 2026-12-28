"""Legacy JSON number formatting must not split equivalent solver settings."""
import hashlib
import json

import pytest

from airfoil_ml.model import training_configuration


def record(tmp_path, name, **changes):
    config = {"settings": {"panels": 160, "timeout": 30, "ncrit": 9.0},
              "solver_sha256": "solver-a", "geometry_version": "v1", "runner_version": 1}
    config["settings"].update(changes.pop("settings", {}))
    config.update(changes)
    folder = tmp_path / name
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"request": config}))
    return {"settings_id": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "solver_sha256": config["solver_sha256"], "run_directory": str(folder)}


def test_equivalent_numeric_settings(tmp_path):
    rows = [record(tmp_path, "old"), record(tmp_path, "new", settings={"timeout": 30.0})]
    assert rows[0]["settings_id"] != rows[1]["settings_id"]
    assert training_configuration(rows)["settings"]["timeout"] == 30


@pytest.mark.parametrize("change", [
    {"settings": {"timeout": 60}}, {"settings": {"panels": 200}},
    {"settings": {"ncrit": 5}}, {"solver_sha256": "solver-b"},
    {"geometry_version": "v2"}, {"runner_version": 2},
])
def test_genuinely_different_configuration_rejected(tmp_path, change):
    with pytest.raises(ValueError, match="one solver/settings"):
        training_configuration([record(tmp_path, "a"), record(tmp_path, "b", **change)])


def test_provenance_must_match_csv(tmp_path):
    row = record(tmp_path, "a")
    row["settings_id"] = "tampered"
    with pytest.raises(ValueError, match="provenance"):
        training_configuration([row])


def test_every_row_has_verified_provenance(tmp_path):
    first = record(tmp_path, "a")
    later = record(tmp_path, "b")
    (tmp_path / "b/result.json").write_text(json.dumps({"request":
        {"settings": {"panels": 200, "timeout": 30, "ncrit": 9.0},
         "solver_sha256": "solver-a", "geometry_version": "v1", "runner_version": 1}}))
    with pytest.raises(ValueError, match="provenance"):
        training_configuration([first, later])


def test_missing_provenance_cannot_merge_groups(tmp_path):
    a = record(tmp_path, "a")
    b = record(tmp_path, "b", settings={"timeout": 30.0})
    (tmp_path / "b/result.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        training_configuration([a, b])
