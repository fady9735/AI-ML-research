"""Fresh 2D checks of selected lift-matched sections, never 3D verification."""
from dataclasses import asdict
from pathlib import Path
import time
from airfoil_ml.xfoil import Conditions, SolverSettings, XFoilRunner
from .geometry import Wing
from airfoil_ml.geometry import Airfoil


def check_sections(report, model_path, xfoil, run_dir):
    if report.get('kind') == 'wing_direct_search':
        report = report.get('best')
    if not report or not report.get('strips'):
        raise ValueError('Use a supported saved wing analysis with matched sections first')
    design = dict(report['design'])
    for name in ('root_airfoil','tip_airfoil'):
        design[name] = Airfoil(**design[name])
    wing = Wing(**design)
    from .analysis import _model
    path = Path(model_path)
    artifact, digest = _model(str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    if digest != report['section_model_sha256']:
        raise ValueError('The active section model differs from the saved analysis; analyse again first')
    settings = SolverSettings(**artifact['solver_configuration']['settings'])
    runner = XFoilRunner(xfoil, run_dir=run_dir, settings=settings)
    if runner.solver_sha256 != artifact['solver_configuration']['solver_sha256']:
        raise ValueError('The XFOIL executable differs from the model training solver')
    started, checks = time.perf_counter(), []
    strips = report['strips']
    for i in sorted({0,len(strips)//2,len(strips)-1}):
        strip = strips[i]
        if strip['alpha_effective_deg'] is None:
            continue
        shape = wing.section(2*strip['y_m']/wing.span)
        result = runner.evaluate(shape, Conditions(strip['alpha_effective_deg'],strip['reynolds']),force=True)
        checks.append({'strip': strip, 'xfoil': result,
                       'cl_difference_from_vlm_strip': result['CL']-strip['cl_vlm'] if result['status']=='ok' else None,
                       'cd_difference_from_section_estimate': result['CD']-strip['cd_profile_estimate'] if result['status']=='ok' else None})
    return {'kind': 'wing_section_xfoil_checks', 'solver_attempts':len(checks),
            'elapsed_seconds':time.perf_counter()-started, 'solver_settings':asdict(settings),
            'checks': checks, 'whole_wing_verified': False,
            'note': 'Fresh XFOIL checks at selected matched section angles. This tests the section lookup only; '
                    'XFOIL does not validate 3D lift, induced drag or whole-wing optimisation.'}
