"""Command line entry point: evaluate, generate, train, predict."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import uuid

from . import Airfoil, Conditions, SolverSettings, XFoilRunner
from .dataset import collect, operating_grid, sample_airfoils
from .aircraft import PROFILES, MissionConditions, get_profile, resolve_requirements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate", "generate", "predict"):
        sub = commands.add_parser(name)
        if name != "generate":
            for flag, default in [("m", .02), ("p", .4), ("t", .12), ("alpha", 4), ("reynolds", 5e5)]:
                sub.add_argument(f"--{flag}", type=float, default=default)
        if name != "predict":
            sub.add_argument("--xfoil", help="Executable path; defaults to XFOIL_BIN or xfoil on PATH")
            sub.add_argument("--run-dir", default="data/runs")
            sub.add_argument("--timeout", type=float, default=30)
            sub.add_argument("--force", action="store_true", help="Run again, including cached failures")
        if name == "generate":
            sub.add_argument("--count", type=int, default=20)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--alphas", type=float, nargs="+", default=[0, 4, 8])
            sub.add_argument("--reynolds", type=float, nargs="+", default=[5e5])
            sub.add_argument("--output", default="data/airfoils.csv")
        if name == "predict":
            sub.add_argument("--model", default="results/model.joblib")
            sub.add_argument("--allow-extrapolation", action="store_true")
    sub = commands.add_parser("train")
    sub.add_argument("--data", default="data/airfoils.csv")
    sub.add_argument("--output", default="results")
    sub.add_argument("--seed", type=int, default=42)
    sub = commands.add_parser("optimise", help="Search shapes and verify them with fresh XFOIL runs")
    sub.add_argument("--model", default="results/model.joblib")
    sub.add_argument("--xfoil")
    sub.add_argument("--output", default="results/optimisation")
    sub.add_argument("--reynolds", type=float, help='Defaults to the selected profile study point')
    sub.add_argument("--seed", type=int, default=11)
    sub.add_argument("--maxiter", type=int, default=200)
    sub.add_argument("--shortlist", type=int, default=20)
    sub.add_argument("--budget", type=int, default=54)
    sub.add_argument('--profile', choices=[p.id for p in PROFILES], default='research')
    sub.add_argument('--min-cl', type=float)
    sub.add_argument('--min-thickness', type=float, help='Chord fraction, for example 0.14')
    sub.add_argument('--max-abs-cm', type=float)
    sub.add_argument('--disable-moment-limit', action='store_true')
    commands.add_parser('profiles', help='List aircraft-inspired section design presets')
    mission = commands.add_parser('mission', help='Calculate wing lift demand and check the section-engine envelope')
    for name, value in vars(MissionConditions()).items():
        mission.add_argument('--' + name.replace('_', '-'), type=float, default=value)
    args = parser.parse_args()
    try:
        if args.command == 'profiles':
            print(json.dumps([p.to_dict() for p in PROFILES], indent=2))
        elif args.command == 'mission':
            print(json.dumps(MissionConditions(**{k: v for k, v in vars(args).items()
                                                 if k != 'command'}).assess(), indent=2))
        elif args.command == "optimise":
            from .optimise import optimise
            reynolds = args.reynolds if args.reynolds is not None else get_profile(args.profile).design[4]
            report = optimise(args.model, args.xfoil, args.output, reynolds,
                              args.seed, args.maxiter, args.shortlist, args.budget, progress=print,
                              profile=args.profile, requirements=resolve_requirements(args.profile,
                                  min_cl=args.min_cl, min_thickness=args.min_thickness,
                                  max_abs_cm=args.max_abs_cm, disable_moment_limit=args.disable_moment_limit))
            print(json.dumps({k: report[k] for k in
                ("status", "output_directory", "solver_attempts", "gain_percent", "winner")}, indent=2))
        elif args.command == "train":
            from .model import train
            print(json.dumps(train(args.data, args.output, args.seed), indent=2))
        elif args.command == "predict":
            from .model import predict
            print(json.dumps(predict(args.model, Airfoil(args.m, args.p, args.t),
                Conditions(args.alpha, args.reynolds), allow_extrapolation=args.allow_extrapolation), indent=2))
        else:
            runner = XFoilRunner(args.xfoil, args.run_dir, SolverSettings(timeout=args.timeout))
            if args.command == "evaluate":
                result = runner.evaluate(Airfoil(args.m, args.p, args.t),
                                         Conditions(args.alpha, args.reynolds), force=args.force)
                print(json.dumps(result, indent=2))
                if result["status"] != "ok":
                    raise SystemExit(1)
            else:
                shapes = sample_airfoils(args.count, args.seed)
                conditions = operating_grid(args.alphas, args.reynolds)
                manifest_dir = Path(args.output).parent / "manifests"
                manifest_dir.mkdir(parents=True, exist_ok=True)
                manifest_path = manifest_dir / f"generation-{uuid.uuid4().hex}.json"
                manifest = {"arguments": vars(args), "sampler": "NACA0012+2412; LatinHypercube-v1",
                            "geometry_ids": [s.geometry_id for s in shapes],
                            "started_at": datetime.now(timezone.utc).isoformat(),
                            "python": platform.python_version(), "platform": platform.platform(),
                            "completed": False}
                manifest_path.write_text(json.dumps(manifest, indent=2))
                successes = failures = cached = 0
                for result in collect(runner, shapes, conditions, args.output, force=args.force):
                    successes += result["status"] == "ok"
                    failures += result["status"] != "ok"
                    cached += result["cached"]
                    print(f"{successes + failures}: {result['status']} "
                          f"alpha={result['alpha']:g} Re={result['reynolds']:g} cached={result['cached']}", flush=True)
                print(f"Saved {args.output}: {successes} successful, {failures} failed, {cached} cache hits")
                manifest.update(completed=True, successes=successes, failures=failures,
                                cache_hits=cached, solver_attempts=successes + failures - cached)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                if not successes:
                    raise SystemExit(1)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
