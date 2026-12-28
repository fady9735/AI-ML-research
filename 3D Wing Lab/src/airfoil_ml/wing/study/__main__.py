"""Run from the 3D Wing Lab root: python -m airfoil_ml.wing.study --help."""
import argparse
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from .benchmark import benchmark
from .mesh import check_mesh
from .protocol import locked, manifest, read_settings
from .reporting import write_report
from .training import train


def main():
    parser = argparse.ArgumentParser(description='Focused wing study: mesh checks → lift-matched labels → fair optimisation comparison.')
    parser.add_argument('stage', choices=('init', 'mesh', 'train', 'benchmark', 'report'))
    parser.add_argument('--config', type=Path, default=Path('research/focused_wing/protocol.json'))
    parser.add_argument('--output', type=Path, default=Path('results/focused-wing-study'))
    parser.add_argument('--pilot', action='store_true', help='Explicitly mark exploratory training/benchmarking; permits failed/unrun gates, never establishes benefit.')
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(Path('.mplconfig').resolve()))
    os.environ.setdefault('OPENMDAO_REPORTS', '0')
    try:
        settings = read_settings(args.config)
        with locked(args.output), threadpool_limits(limits=1):
            frozen = manifest(settings, args.output)
            if args.stage == 'init':
                print(f'Frozen {len(frozen["geometries"])} geometries and {len(frozen["requests"])} design requests in {args.output}.')
            elif args.stage == 'mesh':
                result = check_mesh(settings, args.output)
                print(f'Mesh screen {"PASSED" if result["passed"] else "FAILED"}: {result["solver_calls"]} attempted solves.')
            elif args.stage == 'train':
                result = train(settings, args.output, frozen, args.pilot)
                print(f'Trained separate study model: {result["solver_calls"]} label solves; validation gate {result["validation_gate_passed"]}.')
            elif args.stage == 'benchmark':
                result = benchmark(settings, args.output, frozen, args.pilot)
                print(f'Saved {len(result["records"])} search comparisons. Pilot: {result["pilot"]}.')
            path = write_report(args.output, settings, frozen)
            print(f'Read {path.resolve()}')
    except (ValueError, FileNotFoundError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
