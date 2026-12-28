"""Validated HTTP API for the existing airfoil research engine."""
from collections import defaultdict, deque
import hashlib
import hmac
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

from airfoil_ml import Airfoil, Conditions
from airfoil_ml.dataset import read_dataset
from airfoil_ml.model import predict
from airfoil_ml.aircraft import PROFILES, MissionConditions, get_profile, resolve_requirements
from .config import ROOT, Settings
from .store import JobStore


class Design(BaseModel):
    m: float = Field(0.02, ge=0, le=0.06)
    p: float = Field(0.4, ge=0.2, le=0.7)
    t: float = Field(0.12, ge=0.08, le=0.18)
    alpha: float = Field(4, ge=-2, le=10)
    reynolds: float = Field(500_000, ge=100_000, le=1_000_000)

    def validated(self):
        return Airfoil(self.m, self.p, self.t), Conditions(self.alpha, self.reynolds)


class JobRequest(Design):
    kind: Literal['evaluate', 'generate', 'train', 'optimise']
    count: int = Field(20, ge=10, le=100)
    seed: int = Field(42, ge=0, le=2_147_483_647)
    full_grid: bool = False
    maxiter: int = Field(100, ge=1, le=200)
    shortlist: int = Field(10, ge=1, le=20)
    budget: int = Field(34, ge=1, le=54)
    profile: str = 'research'
    min_cl: float | None = Field(None, gt=0, le=2)
    min_thickness: float | None = Field(None, ge=.08, lt=.18)
    max_abs_cm: float | None = Field(None, gt=0, le=1)
    disable_moment_limit: bool = False

    @model_validator(mode='after')
    def validate_profile(self):
        profile = get_profile(self.profile)
        for name, value in profile.to_dict()['design'].items():
            if name not in self.model_fields_set:
                setattr(self, name, value)
        requirements = resolve_requirements(self.profile, min_cl=self.min_cl, min_thickness=self.min_thickness,
                                            max_abs_cm=self.max_abs_cm, disable_moment_limit=self.disable_moment_limit)
        self.min_cl, self.min_thickness, self.max_abs_cm = (
            requirements.min_cl, requirements.min_thickness, requirements.max_abs_cm)
        return self


class MissionRequest(BaseModel):
    mass_kg: float = Field(600, gt=0, le=1e7)
    wing_area_m2: float = Field(12, gt=0, le=1e5)
    speed_m_s: float = Field(34.03, gt=0, le=2000)
    chord_m: float = Field(.22, gt=0, le=100)
    density_kg_m3: float = Field(1.225, gt=0, le=100)
    dynamic_viscosity_pa_s: float = Field(1.789e-5, gt=0, le=1)
    speed_of_sound_m_s: float = Field(340.3, gt=0, le=2000)
    load_factor: float = Field(1, gt=0, le=20)


class RateGate:
    def __init__(self, limit=120):
        self.limit = limit
        self.events = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key):
        now = time.monotonic()
        with self.lock:
            events = self.events[key]
            while events and events[0] <= now - 60:
                events.popleft()
            if len(events) >= self.limit:
                raise HTTPException(429, 'Too many requests; wait a minute and retry')
            events.append(now)


def create_app(settings: Settings | None = None):
    cfg = settings or Settings.from_env()
    store = JobStore(cfg.db_path)
    gate = RateGate()
    app = FastAPI(title='Airfoil Research Lab API', version='1.0',
                  docs_url=None if cfg.environment == 'production' else '/api/docs',
                  openapi_url=None if cfg.environment == 'production' else '/api/openapi.json')
    app.state.settings = cfg
    app.state.store = store
    if cfg.allowed_origin:
        app.add_middleware(CORSMiddleware, allow_origins=[cfg.allowed_origin],
                           allow_methods=['GET', 'POST'], allow_headers=['Authorization', 'Content-Type'])

    def require_access(request: Request):
        gate.check(request.client.host if request.client else 'unknown')
        if cfg.access_token:
            presented = request.headers.get('authorization', '')
            if presented.startswith('Bearer '):
                key = presented[7:]
                if hmac.compare_digest(key, cfg.access_token):
                    return 'admin'
                if cfg.viewer_token and hmac.compare_digest(key, cfg.viewer_token):
                    return 'viewer'
            raise HTTPException(401, 'Access key required')
        return 'admin'

    def require_admin(role: str = Depends(require_access)):
        if role != 'admin':
            raise HTTPException(403, 'This action requires the research owner key')

    protected = [Depends(require_access)]
    admin_only = [Depends(require_admin)]

    @app.get('/api/v1/aircraft-profiles', dependencies=protected)
    def aircraft_profiles():
        return {'profiles': [p.to_dict() for p in PROFILES]}

    @app.post('/api/v1/mission', dependencies=protected)
    def mission(request: MissionRequest):
        try:
            return MissionConditions(**request.model_dump()).assess()
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get('/api/v1/health')
    def health():
        return {'status': 'ok', 'engine': 'airfoil-ml'}

    @app.get('/api/v1/overview')
    def overview(role: str = Depends(require_access)):
        rows = read_dataset(cfg.dataset_path) if cfg.dataset_path.exists() else []
        model = cfg.model_path
        metrics_path = model.parent / 'metrics.json'
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
        return {'dataset': {'total': len(rows), 'successful': sum(r['status'] == 'ok' for r in rows),
                            'failures': sum(r['status'] != 'ok' for r in rows)},
                'model': {'ready': model.exists(), 'selected': metrics.get('selected_model') if metrics else None,
                          'test': metrics.get('test') if metrics else None,
                          'trained_rows': metrics.get('successful_rows') if metrics else None},
                'solver_ready': shutil.which(cfg.xfoil_binary) is not None,
                'recent_jobs': store.list(5), 'access_role': role}

    @app.post('/api/v1/predict', dependencies=protected)
    def prediction(design: Design):
        if not cfg.model_path.exists():
            raise HTTPException(409, 'Train a model before requesting an estimate')
        try:
            shape, conditions = design.validated()
            result = predict(cfg.model_path, shape, conditions)
            return {'kind': 'model_estimate', 'result': result,
                    'model_sha256': hashlib.sha256(cfg.model_path.read_bytes()).hexdigest()}
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post('/api/v1/jobs', status_code=202, dependencies=admin_only)
    def create_job(request: JobRequest):
        if request.kind in ('evaluate', 'generate', 'optimise') and not shutil.which(cfg.xfoil_binary):
            raise HTTPException(503, 'XFOIL is unavailable on this server')
        if request.kind == 'train' and not cfg.dataset_path.exists():
            raise HTTPException(409, 'Generate a dataset before training')
        if request.kind == 'optimise' and not cfg.model_path.exists():
            raise HTTPException(409, 'Train a model before optimising')
        try:
            request.validated()
            return store.submit(request.kind, request.model_dump(), cfg.max_active_jobs, cfg.max_jobs_per_hour)
        except ValueError as error:
            raise HTTPException(429, str(error)) from error

    @app.get('/api/v1/jobs', dependencies=protected)
    def list_jobs():
        return {'jobs': store.list()}

    @app.get('/api/v1/jobs/{job_id}', dependencies=protected)
    def get_job(job_id: str):
        job = store.get(job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        return job

    @app.post('/api/v1/jobs/{job_id}/cancel', dependencies=admin_only)
    def cancel_job(job_id: str):
        job = store.get(job_id)
        if not job:
            raise HTTPException(404, 'Job not found')
        if job['kind'] == 'train' and job['status'] == 'running':
            raise HTTPException(409, 'Training is finishing; the saved model cannot be interrupted safely')
        store.cancel(job_id)
        return store.get(job_id)

    @app.get('/api/v1/jobs/{job_id}/download/{name}', dependencies=admin_only)
    def download(job_id: str, name: Literal['report', 'airfoil', 'dataset', 'metrics']):
        job = store.get(job_id)
        if not job or job['status'] != 'completed':
            raise HTTPException(404, 'Completed job not found')
        if name == 'dataset' and job['kind'] == 'generate':
            path = cfg.dataset_path
        elif name == 'metrics' and job['kind'] == 'train':
            path = cfg.model_dir / 'metrics.json'
        elif name in ('report', 'airfoil') and job['kind'] == 'optimise':
            output = Path(job['result']['output_directory']).resolve()
            base = (cfg.model_dir / 'optimisation').resolve()
            if not output.is_relative_to(base):
                raise HTTPException(404, 'Artifact not found')
            path = output / ('report.json' if name == 'report' else 'best-airfoil.dat')
        else:
            raise HTTPException(404, 'Artifact not found')
        if not path.exists():
            raise HTTPException(404, 'Artifact not available')
        return FileResponse(path, filename=path.name)

    @app.get('/api/v1/guide', dependencies=protected)
    def guide():
        return PlainTextResponse((ROOT / 'docs/variables-guide.md').read_text())

    @app.get('/api/v1/documents/{name}', dependencies=protected)
    def document(name: Literal['research-plan.docx', 'analysis-guide.docx', 'technical-code-guide.docx']):
        path = ROOT / ('ML Aero Analysis and User Guide.docx' if name == 'analysis-guide.docx'
                       else f'docs/{name}')
        if not path.exists():
            raise HTTPException(404, 'Document not available')
        return FileResponse(path, filename=path.name)

    from .wing import router as wing_router
    app.include_router(wing_router(cfg, protected, admin_only))

    return app


app = create_app()
