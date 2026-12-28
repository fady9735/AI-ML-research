"""Interpret the completed comparison and supplemental checks without retuning."""
from datetime import date
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))
import numpy as np
from airfoil_ml.wing.study.protocol import atomic_json


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT/'results/focused-wing-study')
    args = parser.parse_args()
    folder = args.study
    bench = json.loads((folder/'benchmark.json').read_text())
    training = json.loads((folder/'training-report.json').read_text())
    assessment = json.loads((folder/'paired-assessment.json').read_text())
    independent = json.loads((folder/'robustness/independent.json').read_text())
    sensitivity = json.loads((folder/'robustness/training-sensitivity.json').read_text())
    direct_check_path = folder/'direct-parameterization-check.json'
    direct_check = json.loads(direct_check_path.read_text()) if direct_check_path.exists() else None
    methods = ('direct_slsqp', 'random_search', 'surrogate_de')
    costs = {}
    for method in methods:
        rows = [s for s in bench['summaries'] if s['method'] == method]
        totals = [s['online_seconds']+s['upfront_seconds']+s['common_mesh_setup_seconds'] for s in rows]
        costs[method] = {'mean_all_in_seconds': float(np.mean(totals)),
                         'min_all_in_seconds': min(totals), 'max_all_in_seconds': max(totals),
                         'mean_online_seconds': float(np.mean([s['online_seconds'] for s in rows])),
                         'mean_upfront_seconds': float(np.mean([s['upfront_seconds'] for s in rows])),
                         'mean_setup_seconds': float(np.mean([s['common_mesh_setup_seconds'] for s in rows])),
                         'mean_all_in_calls': float(np.mean([s['all_in_solver_calls'] for s in rows])),
                         'verified_requests': sum(s['verified_requests'] for s in rows),
                         'requests': sum(s['requests'] for s in rows)}
    seeds = sorted({s['seed'] for s in bench['summaries']})
    differences = []
    for seed in seeds:
        selected = {s['method']: s for s in bench['summaries'] if s['seed'] == seed}
        total = lambda s: s['online_seconds']+s['upfront_seconds']+s['common_mesh_setup_seconds']
        differences.append(total(selected['direct_slsqp'])-total(selected['surrogate_de']))
    rng = np.random.default_rng(61031)
    boot = np.mean(rng.choice(differences, size=(10000, len(differences)), replace=True), axis=1)
    time_ci = np.percentile(boot, [2.5, 97.5]).tolist()
    ratios = {m: [] for m in ('random_search', 'surrogate_de', 'baseline')}
    unsupported_gains = {m: 0 for m in methods}
    for direct in (r for r in bench['records'] if r['method'] == 'direct_slsqp'):
        if direct['status'] != 'verified':
            continue
        cd = direct['verification']['comparison_CD_induced']
        ratios['baseline'].append(direct['verification']['baseline'][-1]['CD_induced']/cd)
        for method in ('random_search', 'surrogate_de'):
            peer = next(r for r in bench['records'] if r['method'] == method
                        and r['replicate_seed'] == direct['replicate_seed'] and r['request_index'] == direct['request_index'])
            if peer['status'] == 'verified':
                ratios[method].append(peer['verification']['comparison_CD_induced']/cd)
    for method in methods:
        unsupported_gains[method] = sum(r['status'] == 'verified' and not r['verification']['improvement_supported']
                                        for r in bench['records'] if r['method'] == method)
    independent_checks = independent['checks']
    repeats = [{'sampling_seed': r['sampling_seed'],
                'validation_passed': r['training']['validation_gate_passed'],
                'test_relative_drag_rmse': r['training']['metrics']['test']['drag_relative_rmse'],
                'verified_proposals': sum(p['status'] == 'verified' for p in r['proposals']),
                'proposals': len(r['proposals']),
                'max_drag_ratio_to_original_direct': max((p['ML_to_original_direct_drag_ratio'] for p in r['proposals']
                                                         if 'ML_to_original_direct_drag_ratio' in p), default=None)} for r in sensitivity]
    extra_calls = independent['oas_solver_calls']+independent['aerosandbox_solver_calls']+sum(r['additional_solver_calls'] for r in sensitivity)
    extra_seconds = independent['elapsed_seconds']+sum(r['additional_seconds'] for r in sensitivity)
    if direct_check:
        extra_calls += direct_check['additional_solver_calls']
        extra_seconds += direct_check['additional_seconds']
    summary = {'costs_per_ten_request_sequence': costs, 'paired_time_saving_95pct_seed_bootstrap_seconds': time_ci,
               'bootstrap_scope': 'Optimiser-seed variability at one fixed training dataset/workload, not population-wide uncertainty.',
               'quality_ratios': ratios, 'gains_not_supported_beyond_mesh_changes': unsupported_gains,
               'baseline_within_quality_tolerance': sum(r <= 1.02 for r in ratios['baseline']),
               'baseline_pairs': len(ratios['baseline']),
               'independent_agreement_passed': sum(c.get('agreement_passed', False) for c in independent_checks),
               'independent_cases': len(independent_checks), 'training_repeats': repeats,
               'exploratory_direct_parameterization': direct_check,
               'supplemental_solver_calls': extra_calls, 'supplemental_seconds': extra_seconds,
               'physical_main_label_calls': training['solver_calls'],
               'physical_main_search_calls': sum(r['solver_calls'] for r in bench['records']),
               'physical_training_cost_note': 'The main model is trained once physically and fully charged in every comparison replicate.'}
    atomic_json(folder/'interpreted-results.json', summary)
    image_path = ROOT/'docs/assets/focused-wing-comparison.png'
    image_path.parent.mkdir(exist_ok=True)
    plot(costs, ratios, image_path)
    direct, ml = costs['direct_slsqp'], costs['surrogate_de']
    time_saving = 100*(1-ml['mean_all_in_seconds']/direct['mean_all_in_seconds'])
    call_saving = 100*(1-ml['mean_all_in_calls']/direct['mean_all_in_calls'])
    text = [f'# Focused wing experiment — {date.today().isoformat()}', '',
            '**Question:** When does ML pay off in fixed-area, fixed-span low-speed wing optimisation?', '',
            'This first experiment compares numerical design quality and computational cost. It does not establish physical aircraft performance.', '',
            '**Finding:** ML matched the original direct baseline with lower measured full costs. However, drag improvements were not resolved beyond mesh sensitivity, and an exploratory more efficient direct formulation substantially reduced its call count. A general ML advantage has not been established.', '',
            '## What ran', '',
            '- Fifty fresh NACA 2412 wing geometries, three prescribed-lift labels each, with frozen geometry-grouped splits.',
            '- Ten frozen lift requests × five optimiser seeds × three methods: 150 timed search/verification runs.',
            '- Fixed span 2.4 m, reference area 0.576 m², zero sweep/dihedral; vary taper and tip twist.',
            '- Direct SLSQP, random search, and polynomial-surrogate differential evolution; verification at matched lift on two refined meshes.',
            f"- {training['solver_calls']} upfront real VLM label evaluations, no failed label requests; degree {training['selected_degree']} selected on validation only.",
            f"- Main final-test relative drag RMSE: {100*training['metrics']['test']['drag_relative_rmse']:.3f}%; alpha RMSE: {training['metrics']['test']['alpha_rmse_deg']:.5f}°.", '',
            '## Full costs and verified quality', '',
            'Values are means across the five complete ten-request sequences. All-in includes the common mesh screen, ML label generation/fitting/loading, search, failed attempts and refined verification. The training cost is fully charged in every replicate, not divided by five.', '',
            '| Method | Verified requests | Mean all-in calls | Mean all-in time (s) |', '| --- | ---: | ---: | ---: |']
    for method in methods:
        s = costs[method]
        text.append(f"| {method} | {s['verified_requests']}/{s['requests']} | {s['mean_all_in_calls']:.1f} | {s['mean_all_in_seconds']:.2f} |")
    call_change = f'{call_saving:.1f}% fewer' if call_saving >= 0 else f'{-call_saving:.1f}% more'
    time_change = f'{time_saving:.1f}% less' if time_saving >= 0 else f'{-time_saving:.1f}% more'
    text += ['', f'ML used {call_change} all-in calls and {time_change} all-in time than this direct finite-difference baseline on the ten-request workload.',
             f'Paired mean time saved per ten-request sequence: {np.mean(differences):.2f} s; 95% seed-block bootstrap interval [{time_ci[0]:.2f}, {time_ci[1]:.2f}] s.',
             'This interval describes optimiser-seed variability for one training sample and fixed workload, not uncertainty over all wing designs or machines.',
             f"Every ML/direct pair met the declared 2% quality tolerance: **{assessment['all_requests_comparable']}**. All full call caps held: **{assessment['all_within_equal_cap']}**.", '']
    n = assessment['conditional_break_even_requests']
    text += [f'Conditional timing break-even: approximately **{n} repeated requests** for the measured algorithm/settings; this extrapolation still needs an actual workload-size sweep.' if n is not None else 'No conditional timing break-even was established by the declared quality/cost rules.', '',
             '![Full costs and relative verified drag](assets/focused-wing-comparison.png)', '',
             '## Does the optimisation improve the starting wing meaningfully?', '',
             f"As an additional diagnostic using the already recorded baseline, its chord-refined drag was within the same 2% direct-method quality tolerance in **{summary['baseline_within_quality_tolerance']}/{summary['baseline_pairs']}** comparisons.",
             'This is not an additional timed competitor. If an unoptimised baseline already meets the quality tolerance, matching an optimiser does not by itself show useful design improvement.',
             f"Improvements remained below the measured mesh-change bound in {sum(unsupported_gains.values())}/150 verified runs (50/50 for each method).",
             'A mesh-stable feasible design can still have an improvement too small to distinguish from numerical sensitivity. Interpret computational savings separately from aerodynamic gains.', '',
             '## Independent implementation and new training samples', '',
             f"AeroSandbox agreed within the predeclared 2% drag / 0.2° alpha criteria on **{summary['independent_agreement_passed']}/{summary['independent_cases']}** selected baseline/method cases. Lift was matched again using independently constructed coordinates at the same reference resolution.",
             'Both solvers use VLM assumptions; agreement is numerical consistency, not wind-tunnel/CFD validation.', '',
             '| Fresh sampling seed | Validation passed | Test relative drag RMSE | Verified ML proposals | Largest ML/direct drag ratio |',
             '| ---: | --- | ---: | ---: | ---: |']
    for r in repeats:
        ratio = f"{r['max_drag_ratio_to_original_direct']:.6f}" if r['max_drag_ratio_to_original_direct'] is not None else 'unavailable'
        text.append(f"| {r['sampling_seed']} | {r['validation_passed']} | {100*r['test_relative_drag_rmse']:.3f}% | {r['verified_proposals']}/{r['proposals']} | {ratio} |")
    text += ['', f'Supplemental validation/exploration used {extra_calls} additional attempted solver evaluations and {extra_seconds:.2f} s. It is reported separately from the timed equal-cap experiment and is not hidden in its speedup calculation.',
             'Fresh-model proposal checks are sensitivity experiments, not additional full-cost timing comparisons. The unchanged physical mesh screen was reused with its original provenance disclosed.', '']
    if direct_check:
        text += ['## Exploratory check of the direct parameterisation', '',
                 'After seeing early search-cap exhaustion, an additional SLSQP formulation optimised alpha explicitly under a lift-equality constraint, instead of nesting a root finder inside every shape evaluation. The main results were not changed. It used the same three representative requests, bounds, tolerances and call cap.', '',
                 '| Required CL | Explicit-alpha status | Calls | Time (s) | Original direct time (s) | ML online time (s) |',
                 '| ---: | --- | ---: | ---: | ---: | ---: |']
        for r in direct_check['rows']:
            peers = r['main_method_comparison']
            text.append(f"| {r['target_CL']:.5f} | {r['status']} | {r['solver_calls']} | {r['elapsed_seconds']:.2f} | {peers['direct_slsqp']['elapsed_seconds']:.2f} | {peers['surrogate_de']['elapsed_seconds']:.2f} |")
        text += ['', 'These are diagnostic online timings from different execution periods, not a new controlled timing experiment. Direct optimisation needs no surrogate training. If its reformulation removes the apparent ML advantage, the main break-even estimate is specific to the original nested-trim baseline and cannot be generalised.', '']
        text += [f"On the original ten-request workload, ML additionally pays about {training['generation_seconds']/10:.2f} s and {training['solver_calls']/10:.1f} upfront label calls per request. Comparing only the online-time columns would hide this cost.",
                 'The explicit-alpha checks converged with substantially fewer calls than the original direct formulation. A full repeated-seed, randomised-order comparison against that formulation is needed before claiming a general ML advantage.', '']
    text += ['## Research interpretation and next experiment', '',
             'This is a narrow result for an isolated rigid low-speed wing, prescribed lift, fixed aspect ratio and these particular search budgets. SLSQP uses finite-difference gradients and may exhaust its cap; compare an analytic-gradient direct solver before claiming superiority over a strong direct method.',
             'Methods ran in a fixed order within each request with one numerical thread. Hardware/thermal/cache effects and execution-order bias should be tested with randomised method order in a follow-up experiment.',
             'The next useful refinement is to resolve aerodynamic differences below the current mesh sensitivity and include a baseline-only competitor. Then measure actual repeated-request workloads and uncertainty across more independent training samples. Keep failed outcomes and charge all work consistently.', '',
             'The original application models and Word documents are preserved. The focused study model is separate and has not been installed in the web app.', '',
             '## Reproduction and records', '',
             '- Protocol and main commands: [focused study guide](../research/focused_wing/README.md).',
             '- Predeclared supplemental checks: [robustness protocol](../research/focused_wing/robustness-protocol.md).',
             '- Local main records: `results/focused-wing-study/`, including raw labels, per-run attempts, full budgets and figures.',
             '- Local supplemental records: `results/focused-wing-study/robustness/`.',
             '- Runners: `research/focused_wing/strengthen.py`, `direct_parameterization.py`, then `summarize.py`, after the main benchmark completes.', '']
    path = ROOT/'docs/focused-wing-experiment-results.md'
    path.write_text('\n'.join(text))
    print('Wrote', path, flush=True)


def plot(costs, ratios, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    methods = ('direct_slsqp', 'random_search', 'surrogate_de')
    bottom = np.zeros(3)
    for key, label, colour in [('mean_setup_seconds', 'Common mesh screen', '#bcc3cd'),
                                ('mean_upfront_seconds', 'Labels, fit and loading', '#dd9c41'),
                                ('mean_online_seconds', 'Search and verification', '#3f80ba')]:
        height = [costs[m][key] for m in methods]
        axes[0].bar(range(3), height, bottom=bottom, label=label, color=colour)
        bottom += height
    axes[0].set_xticks(range(3), ['Direct SLSQP', 'Random', 'ML + DE'])
    axes[0].set_ylabel('Mean time for ten requests, including setup (s)')
    axes[0].legend(fontsize=8)
    rng = np.random.default_rng(0)
    for i, method in enumerate(('random_search', 'surrogate_de', 'baseline')):
        values = ratios[method]
        axes[1].scatter(i+rng.uniform(-.1, .1, len(values)), values, s=17, alpha=.65)
    axes[1].axhline(1, color='black', linewidth=.8)
    axes[1].axhline(1.02, color='#a04334', linestyle='--', label='Declared quality tolerance')
    axes[1].set_xticks(range(3), ['Random', 'ML + DE', 'Starting wing'])
    axes[1].set_ylabel('Verified CDi / direct SLSQP CDi')
    axes[1].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=.2)
    axes[1].grid(axis='y', alpha=.2)
    fig.suptitle('Fixed-area wing study: computation and numerical design quality')
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
