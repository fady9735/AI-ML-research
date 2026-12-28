"""Readable results, conservative paired comparisons and scientific plots."""
import json
import math
from pathlib import Path

import numpy as np

from .protocol import atomic_json


def paired_assessment(report):
    rows = report['records']
    paired = []
    for ml in (r for r in rows if r['method'] == 'surrogate_de'):
        direct = next(r for r in rows if r['method'] == 'direct_slsqp'
                      and r['replicate_seed'] == ml['replicate_seed'] and r['request_index'] == ml['request_index'])
        verified = ml['status'] == direct['status'] == 'verified'
        ratio = (ml['verification']['comparison_CD_induced']/direct['verification']['comparison_CD_induced']) if verified else None
        paired.append({'seed': ml['replicate_seed'], 'request': ml['request_index'], 'both_verified': verified,
                       'ML_to_direct_drag_ratio': ratio,
                       'comparable_quality': verified and ratio <= 1+report['quality_tolerance_relative']})
    quality = bool(paired) and all(p['comparable_quality'] for p in paired)
    direct_s = [s for s in report['summaries'] if s['method'] == 'direct_slsqp']
    ml_s = [s for s in report['summaries'] if s['method'] == 'surrogate_de']
    savings = float(np.mean([d['online_seconds']/d['requests']-m['online_seconds']/m['requests']
                             for d, m in zip(direct_s, ml_s)]))
    upfront = float(np.mean([s['upfront_seconds'] for s in ml_s]))
    affordable = all(s['within_equal_cap'] for s in report['summaries'])
    # A pilot can demonstrate execution, never establish research benefit.
    established = quality and affordable and not report['pilot']
    return {'paired': paired, 'all_requests_comparable': quality,
            'all_within_equal_cap': affordable, 'online_seconds_saved_per_request': savings,
            'conditional_break_even_requests': math.ceil(upfront/savings) if established and savings > 0 else None,
            'claim_allowed': established,
            'interpretation': 'Break-even is an extrapolation for this fixed workload and algorithm settings, not a measured guarantee.'}


def write_report(folder, settings, frozen):
    mesh_path, training_path, benchmark_path = (folder/name for name in ('mesh-check.json', 'training-report.json', 'benchmark.json'))
    mesh = json.loads(mesh_path.read_text()) if mesh_path.exists() else None
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else None
    text = ['# Focused wing optimisation study', '', frozen['question'], '',
            '**Scope:** NACA 2412, zero sweep/dihedral, isolated rigid wing; induced drag only.',
            f'Fixed span {settings.span_m:g} m; fixed reference area {settings.area_m2:g} m²; taper {settings.taper_bounds}; tip twist {settings.twist_bounds_deg} degrees.', '',
            'No physical, experimental, full-aircraft or global-optimum claim is made.', '', '## Numerical prerequisite', '']
    if mesh:
        worst = max((v for r in mesh['rows'] for v in r['relative_drag_changes']), default=None)
        text += [f"Mesh screen: **{'passed' if mesh['passed'] else 'failed'}**; {mesh['solver_calls']} solver attempts.",
                 f"Largest sampled relative drag change: {100*worst:.3f}% (threshold {100*settings.mesh_relative_tolerance:.1f}%)." if worst is not None else 'No complete mesh comparison available.',
                 'This screens sampled cases; further refinement and independent verification remain necessary.', '']
    else:
        text += ['Not run. Training and benchmarking require this screen unless explicitly marked as a pilot.', '']
    if training:
        text += ['## Surrogate', '', f"Mode: {'exploratory pilot' if training['pilot'] else 'research'}. Selected polynomial degree {training['selected_degree']} using validation only.",
                 f"Upfront labels: {training['solver_calls']} attempted solves; {training['failed_label_requests']} failed label requests.",
                 f"Generation {training['generation_seconds']:.2f} s; fitting {training['fitting_seconds']:.2f} s.", '',
                 '| Split | Rows | Alpha RMSE (deg) | Relative drag RMSE |', '| --- | ---: | ---: | ---: |']
        for split, m in training['metrics'].items():
            text.append(f"| {split} | {m['rows']} | {m['alpha_rmse_deg']:.5f} | {100*m['drag_relative_rmse']:.3f}% |")
        text += ['', f"Validation gate: {'passed' if training['validation_gate_passed'] else 'failed'}. Final tests cannot alter the selected model.", '']
    if benchmark:
        assessment = paired_assessment(benchmark)
        atomic_json(folder/'paired-assessment.json', assessment)
        text += ['## Equal-cap optimisation comparison', '',
                 '**Exploratory pilot: these results cannot establish research benefit.**' if benchmark['pilot'] else 'All-in costs include mesh setup, labels, search, failed attempts and refined-mesh verification.', '',
                 '| Seed | Method | Verified requests | All-in calls / cap | All-in time (s) |', '| ---: | --- | ---: | ---: | ---: |']
        for s in benchmark['summaries']:
            elapsed = s['online_seconds']+s['upfront_seconds']+s['common_mesh_setup_seconds']
            text.append(f"| {s['seed']} | {s['method']} | {s['verified_requests']}/{s['requests']} | {s['all_in_solver_calls']}/{s['equal_call_cap']} | {elapsed:.2f} |")
        text += ['', benchmark['cost_note'], '',
                 f"Every ML/direct pair has comparable verified quality: **{assessment['all_requests_comparable']}** (ML drag at most 2% above direct).",
                 f"All methods within the full equal cap: **{assessment['all_within_equal_cap']}**."]
        n = assessment['conditional_break_even_requests']
        text += [f'Conditional timing break-even: approximately **{n} requests**; an extrapolation, not an observed result.' if n is not None else 'A timing break-even benefit has not been established.', '']
        _plot(folder, benchmark)
        text += ['![Measured costs and verified quality](comparison.png)', '']
    text += ['## Interpretation and next actions', '',
             '- If the mesh screen fails, revise geometry discretisation/domain in a new study folder; do not relax thresholds after seeing results just to obtain a pass.',
             '- If regression passes but optima fail mesh checks, investigate surrogate exploitation and discretisation before adding training data.',
             '- Repeat training seeds and compare an analytic-gradient direct solver before making a general speedup claim.',
             '- Independently verify promising designs; adding profile drag, stall, structures and full-aircraft performance requires additional models.', '',
             'Frozen settings, source/dependency hashes and requests are in `manifest.json`; raw attempts are in `labels/`, `searches/` and `mesh-check.json`.', '']
    path = folder/'report.md'
    path.write_text('\n'.join(text))
    return path


def _plot(folder, benchmark):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = ('direct_slsqp', 'random_search', 'surrogate_de')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    summaries = benchmark['summaries']
    for index, method in enumerate(methods):
        values = [r for r in summaries if r['method'] == method]
        totals = [r['all_in_solver_calls'] for r in values]
        axes[0].bar(index, np.mean(totals), color=['#3973ac', '#b17830', '#279c80'][index])
        axes[0].scatter(np.full(len(totals), index), totals, color='black', s=12)
        verified = [r['verification']['comparison_CD_induced'] for r in benchmark['records'] if r['method'] == method and r['status'] == 'verified']
        if verified:
            axes[1].scatter(np.full(len(verified), index), verified, alpha=.6, s=18)
        axes[1].text(index, 1.02, f"{sum(r['verified_requests'] for r in values)}/{sum(r['requests'] for r in values)} verified",
                     transform=axes[1].get_xaxis_transform(), ha='center', fontsize=9)
    labels = ['Direct SLSQP', 'Random', 'ML + DE']
    for ax in axes:
        ax.set_xticks(range(3), labels)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('All-in solver attempts per seed')
    axes[1].set_ylabel('Chord-refined induced drag coefficient')
    fig.suptitle('Exploratory pilot — no research benefit established' if benchmark['pilot'] else 'Measured costs and verified wing performance')
    fig.savefig(folder/'comparison.png', dpi=180)
    plt.close(fig)
