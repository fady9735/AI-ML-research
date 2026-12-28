"""Copy local Streamlit research data into website storage without modifying it."""
import csv
import json
from pathlib import Path
import shutil

from airfoil_ml.dataset import FIELDS
from .config import ROOT, Settings


def migrate(cfg: Settings | None = None):
    cfg = cfg or Settings.from_env()
    source_data = ROOT / 'data/airfoils.csv'
    source_runs = ROOT / 'data/runs'
    source_model = ROOT / 'results'
    if not source_data.exists() or not source_runs.exists():
        raise FileNotFoundError('No local Streamlit dataset and raw solver runs found')
    if cfg.dataset_path.exists() or cfg.runs_path.exists() or (cfg.model_dir / 'model.joblib').exists():
        raise FileExistsError('Website data already exists; migration will not overwrite it')
    cfg.dataset_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_runs, cfg.runs_path)
    # Cached responses also contain absolute run paths. Rewrite only those
    # paths in the copy, keeping solver requests and provenance hashes intact.
    for record in cfg.runs_path.rglob('*.json'):
        payload = json.loads(record.read_text())
        old_path = Path(payload.get('run_directory', ''))
        if old_path.parent.resolve() == source_runs.resolve():
            payload['run_directory'] = str((cfg.runs_path / old_path.name).resolve())
            record.write_text(json.dumps(payload, indent=2, allow_nan=False))
    with source_data.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if rows and list(rows[0]) != FIELDS:
        raise ValueError('Unsupported source dataset schema')
    for row in rows:
        original = Path(row['run_directory'])
        if original.parent.resolve() != source_runs.resolve():
            raise ValueError(f'Unexpected run directory in source dataset: {original}')
        target = cfg.runs_path / original.name
        if not (target / 'result.json').exists():
            raise FileNotFoundError(f'Missing copied solver provenance: {target}')
        row['run_directory'] = str(target.resolve())
    with cfg.dataset_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for name in ('model.joblib', 'metrics.json', 'test-predictions.png'):
        source = source_model / name
        if source.exists():
            shutil.copy2(source, cfg.model_dir / name)
    print(json.dumps({'migrated_rows': len(rows), 'destination': str(cfg.data_dir)}, indent=2))


if __name__ == '__main__':
    migrate()
