"""Configuration shared by the API and worker; all generated state is external."""
from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    xfoil_binary: str
    access_token: str
    environment: str
    allowed_origin: str
    max_active_jobs: int = 10
    max_jobs_per_hour: int = 30
    viewer_token: str = ''

    @classmethod
    def from_env(cls):
        environment = os.getenv('SITE_ENV', 'development').lower()
        token = os.getenv('SITE_API_TOKEN', '')
        viewer_token = os.getenv('SITE_VIEWER_TOKEN', '')
        if environment == 'production' and (len(token) < 24 or token.startswith('replace-with-')):
            raise RuntimeError('Set a unique SITE_API_TOKEN of at least 24 characters in production')
        if viewer_token and (len(viewer_token) < 24 or viewer_token.startswith('replace-with-') or viewer_token == token):
            raise RuntimeError('Set a unique SITE_VIEWER_TOKEN of at least 24 characters')
        return cls(
            data_dir=Path(os.getenv('SITE_DATA_DIR', str(ROOT / 'site-data'))).resolve(),
            xfoil_binary=os.getenv('XFOIL_BIN', str(ROOT / '.tools/Xfoil/bin/xfoil')),
            access_token=token,
            environment=environment,
            allowed_origin=os.getenv('SITE_ALLOWED_ORIGIN', ''),
            viewer_token=viewer_token,
        )

    @property
    def db_path(self):
        return self.data_dir / 'jobs.sqlite3'

    @property
    def dataset_path(self):
        return self.data_dir / 'data' / 'airfoils.csv'

    @property
    def runs_path(self):
        return self.data_dir / 'data' / 'runs'

    @property
    def model_dir(self):
        return self.data_dir / 'results'

    @property
    def model_path(self):
        site_model = self.model_dir / 'model.joblib'
        if site_model.exists():
            return site_model
        # The existing research model remains usable on the original Mac.
        if self.environment == 'development' and (ROOT / 'results/model.joblib').exists():
            return ROOT / 'results/model.joblib'
        return site_model

    @property
    def wing_model_path(self):
        site_model = self.model_dir / 'wing-model/model.joblib'
        local_model = ROOT / 'results/wing-model/model.joblib'
        return local_model if (self.environment == 'development' and not site_model.exists()
                              and local_model.exists()) else site_model
