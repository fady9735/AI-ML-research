import numpy as np
import pytest

from airfoil_ml import Airfoil, Conditions, XFoilRunner
from airfoil_ml.dataset import collect, operating_grid, read_dataset, sample_airfoils
from airfoil_ml.model import grouped_split, predict, train
from test_xfoil import executable


def test_group_split():
    groups = np.repeat(np.arange(20), 7)
    a, b, c = grouped_split(groups)
    assert not set(groups[a]) & set(groups[b])
    assert not set(groups[a]) & set(groups[c])
    assert not set(groups[b]) & set(groups[c])
    assert sorted(np.concatenate([a, b, c])) == list(range(len(groups)))
    with pytest.raises(ValueError):
        grouped_split([1, 1, 2])
    assert [len(part) for part in grouped_split(np.arange(100))] == [70, 15, 15]


def test_sampling_anchors_and_grid():
    assert sample_airfoils(20) == sample_airfoils(20)
    assert sample_airfoils(20)[:2] == [Airfoil(0, .4, .12), Airfoil(.02, .4, .12)]
    assert len(operating_grid()) == 21


def test_generate_resume_train_predict(tmp_path):
    # Deliberately synthetic fixture: tests plumbing, never aerodynamic accuracy.
    binary = executable(tmp_path, """from pathlib import Path
import sys
commands = sys.stdin.read()
alpha = float(next(x.split()[1] for x in commands.splitlines() if x.startswith('ALFA')))
Path('polar.txt').write_text(f'alpha CL CD CDp CM\\n{alpha} {0.2 + .1*alpha} {.01 + .0001*alpha} 0.004 {-.02-.002*alpha}\\n')
""")
    runner = XFoilRunner(binary, tmp_path / "runs")
    dataset = tmp_path / "data.csv"
    shapes = sample_airfoils(12)
    conditions = operating_grid([0, 4, 8], [5e5])
    first = list(collect(runner, shapes, conditions, dataset))
    assert len(first) == 36 and all(r["status"] == "ok" for r in first)
    second = list(collect(runner, shapes, conditions, dataset))
    assert all(r["cached"] for r in second)
    assert len(read_dataset(dataset)) == 36
    report = train(dataset, tmp_path / "models")
    assert report["successful_rows"] == 36
    assert (tmp_path / "models/test-predictions.png").exists()
    prediction = predict(tmp_path / "models/model.joblib", Airfoil(), Conditions(), allow_extrapolation=True)
    assert prediction["CD"] > 0 and not prediction["verified_by_xfoil"]
    with pytest.raises(ValueError, match="training bounds"):
        predict(tmp_path / "models/model.joblib", Airfoil(), Conditions(reynolds=1e6))
