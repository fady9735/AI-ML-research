"""CLI for geometry, wing analysis and the first direct-solver design search."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from .geometry import Wing, geometry
from .analysis import Flight, analyse, optimise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['geometry','analyse','optimise','check-sections','predict'])
    for name in ('span','root_chord','tip_chord','sweep','dihedral','tip_twist'):
        parser.add_argument('--'+name.replace('_','-'),type=float,default=getattr(Wing(),name))
    parser.add_argument('--input',default='results/wing/analyse.json')
    parser.add_argument('--xfoil',default='.tools/Xfoil/bin/xfoil')
    parser.add_argument('--run-dir',default='data/wing-section-checks')
    parser.add_argument('--alpha',type=float,default=4)
    parser.add_argument('--span-panels',type=int,default=24)
    parser.add_argument('--chord-panels',type=int,default=16)
    parser.add_argument('--wing-model',default='results/wing-model/model.joblib')
    parser.add_argument('--model',default='results/model.joblib')
    parser.add_argument('--target-cl',type=float,default=.5)
    parser.add_argument('--candidates',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output')
    args=parser.parse_args()
    try:
        wing=Wing(**{k:getattr(args,k) for k in asdict(Wing()) if k not in ('root_airfoil','tip_airfoil')})
        with threadpool_limits(limits=1):
            if args.command=='predict':
                from .surrogate import predict
                result=predict(wing,args.alpha,args.wing_model)
            elif args.command=='check-sections':
                from .validation import check_sections
                result=check_sections(json.loads(Path(args.input).read_text()),args.model,args.xfoil,args.run_dir)
            elif args.command=='geometry':
                result=geometry(wing)
            elif args.command=='analyse':
                result=analyse(wing,Flight(args.alpha),args.model,args.span_panels,args.chord_panels)
            else:
                result=optimise(wing,Flight(args.alpha),args.model,args.target_cl,args.candidates,args.seed,
                                args.span_panels,args.chord_panels)
    except ValueError as error:
        parser.error(str(error))
    path=Path(args.output or f'results/wing/{args.command}.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('Saved',path)
    if 'coefficients' in result:
        print(json.dumps(result['coefficients'],indent=2))
    elif result.get('kind')=='wing_direct_search':
        print(f"{result['solver_calls']} VLM solves; estimated drag reduction: {result['estimated_drag_reduction_percent']}%")


if __name__=='__main__':
    main()
