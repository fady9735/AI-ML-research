"""Run with: python -m streamlit run app.py"""
from pathlib import Path
import os
import json
import hashlib
import uuid
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import streamlit as st

from airfoil_ml import Airfoil, Conditions, XFoilRunner
from airfoil_ml.dataset import collect, operating_grid, sample_airfoils, read_dataset
from airfoil_ml.geometry import coordinates
from airfoil_ml.model import train, predict
from airfoil_ml.optimise import optimise
from airfoil_ml.aircraft import PROFILES, get_profile, DesignRequirements
from airfoil_ml.interface import theme, brand, hero, stats, panel_label, airfoil_plot, error_plot, verification_plot

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/airfoils.csv'
RESULTS = ROOT / 'results'
MODEL = RESULTS / 'model.joblib'

model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest() if MODEL.exists() else None
if ('optimisation' in st.session_state and
        st.session_state['optimisation'].get('model_sha256') != model_hash):
    del st.session_state['optimisation']
if 'optimisation' not in st.session_state:
    reports = sorted((RESULTS/'optimisation').glob('*/report.json'), reverse=True)
    for report_path in reports:
        saved_report = json.loads(report_path.read_text())
        if (saved_report.get('model_sha256') == model_hash and
                saved_report.get('status') in ('verified_candidate_found', 'no_verified_feasible_candidate')):
            st.session_state['optimisation'] = saved_report
            break

st.set_page_config(page_title='Airfoil Research Lab', page_icon='✈️', layout='wide')
theme()
rows = read_dataset(DATA) if DATA.exists() else []
hero()
stats([('Training data', f"{sum(r['status'] == 'ok' for r in rows):,}", 'Converged operating points'),
       ('Surrogate', 'Ready' if MODEL.exists() else 'Not trained', 'Polynomial + extra-trees comparison'),
       ('Design scope', '2D / NACA', 'Continuous four-digit geometry')])

with st.sidebar:
    brand()
    panel_label('WORKSPACE')
    st.page_link('pages/1_Reference.py', label='📖 Coefficients & data explained')
    st.divider()
    profile_id = st.selectbox('Aircraft design profile', [p.id for p in PROFILES], format_func=lambda key: get_profile(key).name)
    profile = get_profile(profile_id)
    st.caption(profile.purpose)
    st.caption(profile.limitation)
    st.header('Session overview')
    st.caption('Your data and designs stay in this local project.')
    st.write('**Model:** ' + ('Ready' if MODEL.exists() else 'Not trained yet'))
    if DATA.exists():
        rows = read_dataset(DATA)
        st.write(f"**Dataset:** {sum(r['status'] == 'ok' for r in rows)} successful points / {len(rows)} total")
    with st.expander('Advanced: XFOIL location'):
        solver = st.text_input('Path to the XFOIL executable', value=os.environ.get('XFOIL_BIN', str(ROOT / '.tools/Xfoil/bin/xfoil')))
    st.divider()
    st.caption('Start with Explore, or build a new dataset before training. Every prediction can be checked with XFOIL.')
    st.markdown('[Read the research plan](https://github.com/tnt197/airfoil-ml-optimization/blob/main/docs/research-plan.docx)')


def show_coefficients(result, label):
    st.subheader(label)
    columns = st.columns(4)
    for column, title, value in zip(columns, ['Lift coefficient (CL)', 'Drag coefficient (CD)',
                                            'Pitching moment (CM)', 'Lift / drag'],
                                    [result['CL'], result['CD'], result['CM'], result['CL']/result['CD']]):
        column.metric(title, f'{value:.4f}')
    st.caption('Higher lift/drag means greater aerodynamic efficiency at this operating point. It does not establish the best design for every application.')


def error_message(error):
    st.error(str(error))
    st.caption('Check the XFOIL location and your dataset/model. The README includes setup and troubleshooting instructions.')


explore, generate, training, design = st.tabs(['01  Explore', '02  Dataset', '03  Train', '04  Optimise'])
with explore:
    st.header('Your next airfoil starts here.')
    st.write('An airfoil is a wing cross-section. These controls change its curvature, thickness and angle to the airflow.')
    left, right = st.columns([1, 2], gap='large')
    with left, st.container(border=True):
        panel_label('01 / GEOMETRY & FLOW')
        camber = st.slider('Camber — mean-line curve height (% of chord)', 0.0, 6.0, profile.design[0]*100, .1, key=f'camber-{profile_id}',
                           help='Chord is the distance from the leading edge to the trailing edge. Zero camber gives a symmetric airfoil.')
        position = st.slider('Camber position (% along chord)', 20.0, 70.0, profile.design[1]*100, 1.0, key=f'position-{profile_id}')
        thickness = st.slider('Thickness (% of chord)', 8.0, 18.0, profile.design[2]*100, .1, key=f'thickness-{profile_id}')
        alpha = st.slider('Angle of attack (degrees)', -2.0, 10.0, float(profile.design[3]), .5, key=f'alpha-{profile_id}')
        reynolds = st.select_slider('Reynolds number', options=[100000, 250000, 500000, 750000, 1000000], value=int(profile.design[4]), key=f'reynolds-{profile_id}',
            help='Describes flow conditions based on speed, chord and fluid properties. Keep 500,000 for the starter model.')
    shape = Airfoil(camber/100, position/100, thickness/100)
    conditions = Conditions(alpha, reynolds)
    with right, st.container(border=True):
        panel_label('LIVE SECTION / NORMALISED CHORD')
        fig = airfoil_plot(shape)
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Shape shown at zero rotation so geometry changes are easy to see. Angle of attack is applied by the solver. Mach number is fixed at 0.1.')
        a, b = st.columns(2)
        prediction_clicked = a.button('Estimate with the model', disabled=not MODEL.exists(), use_container_width=True, type='primary')
        evaluation_clicked = b.button('Check with XFOIL', use_container_width=True)
        if prediction_clicked or evaluation_clicked:
            try:
                with st.spinner('Calculating…'):
                    result = (predict(MODEL, shape, conditions) if prediction_clicked else
                              XFoilRunner(solver, ROOT/'data/runs').evaluate(shape, conditions))
                st.session_state['exploration'] = {'inputs': [camber, position, thickness, alpha, reynolds],
                    'result': result, 'prediction': prediction_clicked}
            except (ValueError, FileNotFoundError, OSError) as error:
                error_message(error)
        saved = st.session_state.get('exploration')
        if saved and saved['inputs'] == [camber, position, thickness, alpha, reynolds]:
            r = saved['result']
            if r.get('status') == 'failed':
                st.warning('XFOIL did not produce a converged result. This point will not be used as a training label.')
                st.code(r['error'])
            else:
                show_coefficients(r, 'Model estimate — not verified' if saved['prediction'] else 'XFOIL result')
                if r.get('cached'):
                    st.caption('Reused an identical previous solver run.')

with generate:
    st.header('Build the data. Teach the model.')
    st.write('XFOIL evaluates different shapes and operating conditions. More coverage helps the model, but takes more solver runs.')
    count_column, seed_column = st.columns(2)
    count = count_column.number_input('Number of airfoil shapes', min_value=10, max_value=1000, value=20, step=10)
    sampling_seed = seed_column.number_input('Sample seed', min_value=0, value=42, help='Same settings and seed reuse the same shapes. Change the seed for a new batch.')
    full_grid = st.checkbox('Use the research pilot grid: 7 angles × 3 Reynolds numbers', value=False)
    grid = operating_grid() if full_grid else operating_grid([0, 4, 8], [500000])
    st.info(f'{count} shapes × {len(grid)} conditions = {count * len(grid):,} requested points. Existing exact matches are reused. Failed points are saved separately from usable labels.')
    if st.button('Generate training data', type='primary'):
        try:
            bar = st.progress(0.0)
            status = st.empty()
            success = failed = cached = 0
            runner = XFoilRunner(solver, ROOT/'data/runs')
            manifest_dir = ROOT/'data/manifests'
            manifest_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = manifest_dir / f'ui-generation-{uuid.uuid4().hex}.json'
            manifest = {'started_at': datetime.now(timezone.utc).isoformat(), 'seed': sampling_seed,
                        'count': count, 'full_pilot_grid': full_grid,
                        'sampler': 'NACA0012+2412; LatinHypercube-v1', 'completed': False}
            manifest_path.write_text(json.dumps(manifest, indent=2))
            for i, result in enumerate(collect(runner, sample_airfoils(count, sampling_seed), grid, DATA)):
                success += result['status'] == 'ok'
                failed += result['status'] != 'ok'
                cached += result['cached']
                bar.progress((i+1)/(count*len(grid)))
                status.write(f'{i+1}/{count*len(grid)} points · {success} successful · {failed} failed · {cached} reused')
            manifest.update(completed=True, successful=success, failed=failed, cache_hits=cached,
                            solver_attempts=success+failed-cached)
            manifest_path.write_text(json.dumps(manifest, indent=2))
            st.success('Dataset saved. Next, open the Train tab.')
        except (ValueError, FileNotFoundError, OSError) as error:
            error_message(error)

with training:
    st.header('Turn solver data into a fast surrogate.')
    st.write('We compare polynomial regression and extra-trees models. Entire airfoil shapes are kept apart for training, validation and testing, so the model cannot see test shapes during training.')
    st.caption('At least 10 successful geometries are needed. Training replaces the current model; existing optimisation runs keep their own reports and model hashes.')
    if st.button('Train model', disabled=not DATA.exists(), type='primary'):
        try:
            with st.spinner('Training and evaluating the models…'):
                report = train(DATA, RESULTS)
            st.session_state['training_report'] = report
            st.session_state.pop('optimisation', None)
            st.success('Model saved. You can now estimate performance or search for a better shape.')
        except (ValueError, FileNotFoundError, OSError) as error:
            error_message(error)
    if 'training_report' not in st.session_state and (RESULTS/'metrics.json').exists():
        st.session_state['training_report'] = json.loads((RESULTS/'metrics.json').read_text())
    if 'training_report' in st.session_state:
        report = st.session_state['training_report']
        st.write('Selected model:', report['selected_model'])
        st.write('Test errors (lower is better):')
        st.dataframe([{'Coefficient': name, **value} for name, value in report['test'].items()], hide_index=True)
        st.caption('MAE is average absolute error; RMSE gives greater weight to larger errors. These compare with XFOIL, not physical experiments.')
        fig = error_plot(report)
        st.pyplot(fig)
        plt.close(fig)
        with st.expander('View the exported test parity plot'):
            if (RESULTS/'test-predictions.png').exists():
                st.image(str(RESULTS/'test-predictions.png'))

with design:
    st.header('Find a shape worth checking.')
    st.write('The model searches for high section lift/drag under the selected aircraft-inspired requirements. XFOIL checks the shortlist with fresh runs. Presets do not simulate a whole aircraft.')
    st.info('The current model limits the search to its training ranges. This demonstration does not replace the full pilot, repeated-seed comparisons or sensitivity checks in the research plan.')
    design_re = st.selectbox('Design Reynolds number', [100000, 250000, 500000, 750000, 1000000], index=[100000, 250000, 500000, 750000, 1000000].index(int(profile.design[4])), key=f'design-re-{profile_id}')
    min_cl = st.number_input('Minimum section CL', min_value=.01, max_value=2.0, value=profile.requirements.min_cl, step=.05, key=f'cl-{profile_id}')
    min_t = st.number_input('Minimum thickness percent', min_value=8.0, max_value=17.9, value=profile.requirements.min_thickness*100, step=.1, key=f't-{profile_id}')
    limit_cm = st.checkbox('Limit absolute pitching moment', value=profile.requirements.max_abs_cm is not None, key=f'limit-{profile_id}')
    max_cm = st.number_input('Maximum absolute CM', min_value=.001, max_value=1.0, value=profile.requirements.max_abs_cm or .1, step=.01, key=f'cm-{profile_id}') if limit_cm else None
    requirements = DesignRequirements(min_cl, min_t/100, max_cm)
    with st.expander('Search settings'):
        seed = st.number_input('Search seed', min_value=0, value=11)
        candidates = st.slider('Maximum designs to check', 1, 20, 20)
        generations = st.slider('Maximum search generations', 10, 200, 200, 10)
        budget = st.number_input('Maximum fresh XFOIL attempts', min_value=1, max_value=1000, value=54,
            help='Includes seven NACA 2412 reference points, candidates and up to one retry for failed runs. A small budget may leave no room for candidate checks.')
    if st.button('Find and verify a design', disabled=not MODEL.exists(), type='primary'):
        try:
            status = st.empty()
            with st.spinner('Searching and checking designs…'):
                report = optimise(MODEL, solver, RESULTS/'optimisation', design_re, seed,
                                  generations, candidates, budget, progress=status.write,
                                  profile=profile_id, requirements=requirements)
            status.success('Search and verification finished. Results are saved below.')
            st.session_state['optimisation'] = report
        except (ValueError, FileNotFoundError, OSError) as error:
            error_message(error)
    if 'optimisation' in st.session_state:
        report = st.session_state['optimisation']
        winner = report['winner']
        st.caption(f"Result at Reynolds {report['search']['reynolds']:,}, seed {report['search']['seed']}. {report['solver_attempts']} fresh solver attempts.")
        if report['budget_exhausted']:
            st.warning('The solver budget was exhausted. Check the report for unverified candidates.')
        if winner:
            st.success('A feasible candidate was verified by XFOIL. This is the best candidate checked in this run, not a proven global optimum.')
            m, p, t, angle = winner['design']
            st.write(f'**Camber:** {m*100:.2f}% · **Camber position:** {p*100:.1f}% · **Thickness:** {t*100:.2f}% · **Angle:** {angle:.2f}°')
            show_coefficients(winner['result'], 'Verified performance')
            if report['gain_percent'] is not None:
                st.write(f"Lift/drag change versus the best feasible NACA 2412 reference point: **{report['gain_percent']:+.1f}%**.")
                st.caption('Exploratory solver comparison only. Panel/transition sensitivity and independent physical validation have not been performed; large apparent gains can be unreliable.')
            path = Path(report['output_directory'])
            fig = verification_plot(report)
            st.pyplot(fig)
            plt.close(fig)
            st.download_button('Download airfoil coordinates', (path/'best-airfoil.dat').read_bytes(), 'best-airfoil.dat')
        else:
            st.warning('No feasible candidate was verified. More data or a larger verification budget may be needed; no winning design is claimed.')
        st.download_button('Download full run report', (Path(report['output_directory'])/'report.json').read_bytes(), 'optimisation-report.json')
