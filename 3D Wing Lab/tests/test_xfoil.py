import json
import hashlib
from pathlib import Path
import sys

import pytest

from airfoil_ml import Airfoil, Conditions, SolverSettings, XFoilRunner
from airfoil_ml.xfoil import parse_polar

POLAR = "alpha CL CD CDp CM Top_Xtr Bot_Xtr\n ------\n 4.000 0.70 0.009 0.004 -0.05 0.5 0.6\n"


def executable(tmp_path, body):
    path = tmp_path / "fake-xfoil"
    path.write_text(f"#!{Path(sys.executable).resolve()}\n" + body)
    path.chmod(0o755)
    return path


def test_polar_parser():
    assert parse_polar(POLAR, 4) == {"CL": .70, "CD": .009, "CM": -.05}
    for polar, alpha in [(POLAR, 5), (POLAR.replace("0.009", "-0.01"), 4),
                         (POLAR.replace("0.70", "nan"), 4), ("", 4)]:
        with pytest.raises(ValueError):
            parse_polar(polar, alpha)


def test_run_cache_and_force(tmp_path):
    binary = executable(tmp_path, f"from pathlib import Path\nPath('polar.txt').write_text({POLAR!r})\n")
    runner = XFoilRunner(binary, tmp_path / "runs")
    first = runner.evaluate(Airfoil(), Conditions())
    assert first["status"] == "ok" and not first["cached"]
    assert runner.evaluate(Airfoil(), Conditions())["cached"]
    second = runner.evaluate(Airfoil(), Conditions(), force=True)
    assert second["run_directory"] != first["run_directory"]
    assert Path(first["run_directory"], "commands.in").exists()
    assert json.loads(Path(second["run_directory"], "result.json").read_text())["CL"] == .7
    changed = XFoilRunner(binary, tmp_path / "runs", SolverSettings(ncrit=7))
    assert changed.evaluate(Airfoil(), Conditions())["key"] != first["key"]


def test_equivalent_numeric_solver_settings_share_cache(tmp_path):
    binary = executable(tmp_path, f"from pathlib import Path\nPath('polar.txt').write_text({POLAR!r})\n")
    integer = XFoilRunner(binary, tmp_path / "runs", SolverSettings(timeout=30))
    floating = XFoilRunner(binary, tmp_path / "runs", SolverSettings(timeout=30.0))
    original = integer.evaluate(Airfoil(), Conditions())
    reused = floating.evaluate(Airfoil(), Conditions())
    assert original["key"] == reused["key"]
    assert reused["cached"]


def test_legacy_integer_timeout_cache_is_reused(tmp_path):
    binary = executable(tmp_path, f"from pathlib import Path\nPath('polar.txt').write_text({POLAR!r})\n")
    runner = XFoilRunner(binary, tmp_path / "runs")
    result = runner.evaluate(Airfoil(), Conditions())
    old_request = {**result["request"], "settings": {**result["request"]["settings"], "timeout": 30}}
    old_key = hashlib.sha256(json.dumps(old_request, sort_keys=True).encode()).hexdigest()
    old_result = {**result, "key": old_key, "request": old_request}
    (tmp_path / "runs" / f"{result['key']}.json").unlink()
    (tmp_path / "runs" / f"{old_key}.json").write_text(json.dumps(old_result))
    reused = runner.evaluate(Airfoil(), Conditions())
    assert reused["cached"] and reused["key"] == old_key


@pytest.mark.parametrize("body,expected", [
    ("import time\ntime.sleep(3)\n", "exceeded"),
    ("raise SystemExit(1)\n", "exited"),
    ("print('VISCAL: Convergence failed')\n", "polar.txt"),
])
def test_failures_are_not_labels(tmp_path, body, expected):
    timeout = .1 if expected == "exceeded" else 5
    runner = XFoilRunner(executable(tmp_path, body), tmp_path / "runs", SolverSettings(timeout=timeout))
    result = runner.evaluate(Airfoil(), Conditions())
    assert result["status"] == "failed"
    assert result["CL"] is None and result["CD"] is None and result["CM"] is None
    assert expected in result["error"]


def test_missing_solver(tmp_path):
    with pytest.raises(FileNotFoundError, match="XFOIL"):
        XFoilRunner(tmp_path / "missing")


@pytest.mark.parametrize("kwargs", [{"alpha": 30}, {"reynolds": 0}, {"mach": .5}])
def test_conditions_envelope(kwargs):
    with pytest.raises(ValueError):
        Conditions(**kwargs)
