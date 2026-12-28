"""Bounded wing endpoints; reuse the site's owner/viewer authorization."""
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import threading
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from threadpoolctl import threadpool_limits
from airfoil_ml.geometry import Airfoil
from airfoil_ml.wing.geometry import Wing, geometry
from airfoil_ml.wing.analysis import Flight, analyse, optimise


class SectionInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    m: float = Field(.02, ge=0, le=.06)
    p: float = Field(.4, ge=.2, le=.7)
    t: float = Field(.12, ge=.08, le=.18)


class WingInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    span: float = Field(2.4, ge=.4, le=12)
    root_chord: float = Field(.30, ge=.08, le=1)
    tip_chord: float = Field(.18, ge=.08, le=1)
    sweep: float = Field(5, ge=0, le=20)
    dihedral: float = Field(3, ge=0, le=10)
    tip_twist: float = Field(-2, ge=-6, le=4)
    root_airfoil: SectionInput = Field(default_factory=SectionInput)
    tip_airfoil: SectionInput = Field(default_factory=SectionInput)

    def wing(self):
        values = self.model_dump()
        values['root_airfoil'] = Airfoil(**values['root_airfoil'])
        values['tip_airfoil'] = Airfoil(**values['tip_airfoil'])
        return Wing(**values)


class AnalysisInput(WingInput):
    alpha: float = Field(4, ge=-2, le=10)
    density: float = Field(1.225, ge=.1, le=2)
    viscosity: float = Field(1.789e-5, ge=1e-5, le=3e-5)
    speed_of_sound: float = Field(340.3, ge=280, le=360)
    span_panels: int = Field(24, ge=8, le=64)
    chord_panels: int = Field(16, ge=2, le=32)

    def wing(self):
        return WingInput(**self.model_dump(include=set(WingInput.model_fields))).wing()

    def flight(self):
        return Flight(**self.model_dump(include={'alpha','density','viscosity','speed_of_sound'}))


class SearchInput(AnalysisInput):
    target_cl: float = Field(.5, ge=.2, le=.9)
    candidates: int = Field(8, ge=2, le=20)
    seed: int = Field(42, ge=0, le=2_147_483_647)


class PredictionInput(WingInput):
    alpha: float = Field(4, ge=-2, le=10)

    def wing(self):
        return WingInput(**self.model_dump(include=set(WingInput.model_fields))).wing()


def router(cfg, protected, admin_only):
    routes = APIRouter(prefix='/api/v1/wing')
    gate = threading.Lock()

    @contextmanager
    def compute():
        if not gate.acquire(blocking=False):
            raise HTTPException(409, 'A wing calculation is already running. Wait for it to finish.')
        try:
            with threadpool_limits(limits=1):
                yield
        except (ValueError, OverflowError) as error:
            raise HTTPException(422, str(error)) from error
        except ImportError as error:
            raise HTTPException(503, 'Install requirements-wing.txt in this copy’s Python environment.') from error
        finally:
            gate.release()

    def save(report):
        path = cfg.model_dir / 'wing'
        path.mkdir(parents=True, exist_ok=True)
        identity = uuid4().hex
        report['run_id'] = identity
        (path/f'{identity}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        return report

    @routes.post('/geometry', dependencies=protected)
    def preview(request: WingInput):
        try:
            return geometry(request.wing())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @routes.get('/model-status', dependencies=protected)
    def model_status():
        if not cfg.wing_model_path.exists():
            return {'ready': False, 'note': 'No validated wing-surrogate artifact is installed.'}
        from airfoil_ml.wing.surrogate import load
        artifact, digest = load(cfg.wing_model_path)
        report = artifact['report']
        return {'ready': True, 'sha256': digest, 'selected': artifact['selected'],
                'bounds': dict(zip(artifact['features'], artifact['bounds'])),
                'counts': report['counts'], 'independent': report['metrics']['independent'],
                'mesh': artifact['mesh'], 'note': 'Held-out numerical fidelity; not experimental validation.'}

    @routes.get('/validation-report', dependencies=protected)
    def validation_report():
        from .config import ROOT
        path = ROOT / 'docs/wing-validation-report.md'
        if not path.exists():
            raise HTTPException(404, 'The wing validation campaign report is not available yet.')
        return FileResponse(path, media_type='text/markdown', filename=path.name)

    @routes.post('/predict', dependencies=protected)
    def estimate(request: PredictionInput):
        if not cfg.wing_model_path.exists():
            raise HTTPException(409, 'Train and validate the dedicated wing model first.')
        from airfoil_ml.wing.surrogate import predict
        with compute():
            return predict(request.wing(), request.alpha, cfg.wing_model_path)

    @routes.post('/analyse', dependencies=admin_only)
    def analysis(request: AnalysisInput):
        with compute():
            return save(analyse(request.wing(), request.flight(), cfg.model_path,
                                request.span_panels, request.chord_panels))

    @routes.post('/optimise', dependencies=admin_only)
    def search(request: SearchInput):
        if not cfg.model_path.exists():
            raise HTTPException(409, 'A trained section model is required for total-drag search.')
        with compute():
            return save(optimise(request.wing(), request.flight(), cfg.model_path,
                                 request.target_cl, request.candidates, request.seed,
                                 request.span_panels, request.chord_panels))

    return routes
