"""Polynomial and extra-trees surrogates selected on geometry-held-out validation."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .dataset import FEATURES, TARGETS, read_dataset

MODEL_FEATURES = ["m", "p", "t", "alpha", "log10_reynolds"]


def feature_vector(row):
    return [float(row[k]) for k in ("m", "p", "t", "alpha")] + [float(np.log10(float(row["reynolds"])))]


def grouped_split(groups, seed=42):
    groups = np.asarray(groups)
    if len(np.unique(groups)) < 10:
        raise ValueError("Need at least 10 successful geometries for train/validation/test splits")
    indices = np.arange(len(groups))
    held_out_count = int(np.ceil(.15 * len(np.unique(groups))))
    development, test = next(GroupShuffleSplit(n_splits=1, test_size=held_out_count,
                                               random_state=seed).split(indices, groups=groups))
    train_local, validation_local = next(GroupShuffleSplit(n_splits=1, test_size=held_out_count,
        random_state=seed + 1).split(development, groups=groups[development]))
    return development[train_local], development[validation_local], test


def _physical(predictions):
    result = np.asarray(predictions).copy()
    result[:, 1] = np.exp(result[:, 1])
    if not np.isfinite(result).all() or (result[:, 1] <= 0).any():
        raise ValueError("Model produced invalid coefficients")
    return result


def _metrics(actual, predicted):
    return {target: {"mae": float(np.abs(actual[:, i] - predicted[:, i]).mean()),
                     "rmse": float(np.sqrt(np.mean((actual[:, i] - predicted[:, i])**2)))}
            for i, target in enumerate(TARGETS)}


def training_configuration(rows):
    """Compare verified configuration values, retaining legacy CSV hash identities.

    JSON hashes distinguish 30 from 30.0; Python numeric equality does not.
    Never infer equivalence from hashes alone when raw provenance is missing.
    """
    groups = {}
    for row in rows:
        groups.setdefault((row["settings_id"], row["solver_sha256"]), []).append(row)
    configurations = []
    for (settings_id, solver_sha), group in groups.items():
        group_config = None
        for row in group:
            record = Path(row["run_directory"]) / "result.json"
            if not record.exists():
                raise ValueError(f"Cannot verify solver configuration: missing {record}")
            request = json.loads(record.read_text())["request"]
            config = {k: v for k, v in request.items() if k not in ("geometry", "conditions")}
            identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            if identity != settings_id or config.get("solver_sha256") != solver_sha:
                raise ValueError("Raw solver provenance does not match the training CSV")
            if group_config is None:
                group_config = config
            elif config != group_config:
                raise ValueError("Train on one solver/settings configuration; use separate CSVs for sensitivity studies")
        configurations.append(group_config)
    if any(config != configurations[0] for config in configurations[1:]):
        raise ValueError("Train on one solver/settings configuration; use separate CSVs for sensitivity studies")
    return configurations[0]


def train(dataset="data/airfoils.csv", output="results", seed=42):
    rows = read_dataset(dataset)
    valid = [row for row in rows if row["status"] == "ok"]
    if not valid:
        raise ValueError("Dataset contains no successful XFOIL results")
    solver_configuration = training_configuration(valid)
    x = np.array([feature_vector(row) for row in valid])
    y = np.array([[float(row[k]) for k in TARGETS] for row in valid])
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y[:, 1] <= 0).any():
        raise ValueError("Invalid training inputs or coefficients")
    groups = np.array([row["geometry_id"] for row in valid])
    train_idx, val_idx, test_idx = grouped_split(groups, seed)
    transformed = y.copy()
    transformed[:, 1] = np.log(y[:, 1])
    candidates = {
        f"polynomial_ridge_alpha_{alpha:g}": make_pipeline(StandardScaler(),
            PolynomialFeatures(2, include_bias=False), StandardScaler(),
            MultiOutputRegressor(Ridge(alpha=alpha), n_jobs=1))
        for alpha in (.01, .1, 1, 10)
    }
    candidates.update({f"extra_trees_leaf_{leaf}": MultiOutputRegressor(
        ExtraTreesRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=1.0,
                            random_state=seed, n_jobs=1), n_jobs=1) for leaf in (1, 2, 5)})
    # Plan: mean normalised target RMSE in physical coefficient units.
    scale = y[train_idx].std(axis=0)
    if (scale <= 1e-12).any():
        raise ValueError("A target has zero training variance; collect more varied data")
    validation = {}
    for name, estimator in candidates.items():
        estimator.fit(x[train_idx], transformed[train_idx])
        prediction = _physical(estimator.predict(x[val_idx]))
        validation[name] = {"mean_normalised_rmse": float(np.mean(np.sqrt(np.mean(
            (prediction - y[val_idx])**2, axis=0)) / scale)),
            "coefficients": _metrics(y[val_idx], prediction)}
    chosen = min(validation, key=lambda name: validation[name]["mean_normalised_rmse"])
    model = candidates[chosen]
    predicted = _physical(model.predict(x[test_idx]))
    report = {"selected_model": chosen, "seed": seed, "sklearn_version": sklearn.__version__,
              "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
              "total_rows": len(rows), "successful_rows": len(valid),
              "failure_rate": (len(rows) - len(valid)) / len(rows),
              "validation": validation, "test": _metrics(y[test_idx], predicted),
              "split_geometry_ids": {name: sorted(set(groups[idx].tolist())) for name, idx in
                 [("train", train_idx), ("validation", val_idx), ("test", test_idx)]},
              "split_rows": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
              "note": "Selected using validation only; no refit on validation/test. Small-sample metrics are exploratory."}
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    artifact = {"model": model, "features": MODEL_FEATURES, "targets": TARGETS,
                "solver_configuration": solver_configuration,
                "minimum": x[train_idx].min(axis=0), "maximum": x[train_idx].max(axis=0),
                "settings_id": valid[0]["settings_id"],
                "source_settings_ids": sorted({r["settings_id"] for r in valid}), "report": report}
    # Publish the model last, so an interrupted training run leaves the
    # previous usable model in place.
    with tempfile.TemporaryDirectory(dir=path) as temporary:
        temporary = Path(temporary)
        joblib.dump(artifact, temporary / "model.joblib")
        (temporary / "metrics.json").write_text(json.dumps(report, indent=2))
        _plot(y[test_idx], predicted, temporary / "test-predictions.png")
        os.replace(temporary / "test-predictions.png", path / "test-predictions.png")
        os.replace(temporary / "metrics.json", path / "metrics.json")
        os.replace(temporary / "model.joblib", path / "model.joblib")
    return report


def predict(model_path, airfoil, conditions, *, allow_extrapolation=False):
    """Only load model files you trust: joblib uses pickle."""
    artifact = joblib.load(model_path)
    inputs = {**asdict(airfoil), **asdict(conditions)}
    x = np.array([feature_vector(inputs)])
    outside = (x[0] < artifact["minimum"] - 1e-12) | (x[0] > artifact["maximum"] + 1e-12)
    if outside.any() and not allow_extrapolation:
        names = [name for name, flag in zip(artifact["features"], outside) if flag]
        raise ValueError(f"Outside training bounds for {names}; generate more data or explicitly allow extrapolation")
    coefficients = dict(zip(TARGETS, map(float, _physical(artifact["model"].predict(x))[0])))
    return {**coefficients, "CL/CD": coefficients["CL"] / coefficients["CD"],
            "outside_training_bounds": bool(outside.any()), "verified_by_xfoil": False}


def _plot(actual, predicted, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for i, (axis, name) in enumerate(zip(axes, TARGETS)):
        axis.scatter(actual[:, i], predicted[:, i], s=20)
        low = min(actual[:, i].min(), predicted[:, i].min())
        high = max(actual[:, i].max(), predicted[:, i].max())
        axis.plot([low, high], [low, high], "k--", linewidth=1)
        axis.set(xlabel=f"XFOIL {name}", ylabel=f"Predicted {name}", title=name)
    fig.savefig(filename, dpi=160)
    plt.close(fig)
