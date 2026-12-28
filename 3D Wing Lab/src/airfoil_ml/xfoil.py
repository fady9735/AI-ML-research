"""Run one operating point per isolated XFOIL process, with an auditable cache."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .geometry import Airfoil, coordinates, section_area


@dataclass(frozen=True)
class Conditions:
    alpha: float = 4.0  # degrees
    reynolds: float = 500_000.0
    mach: float = 0.1

    def __post_init__(self):
        for name in ("alpha", "reynolds", "mach"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not np.isfinite([self.alpha, self.reynolds, self.mach]).all():
            raise ValueError("Operating conditions must be finite")
        if not (-2 <= self.alpha <= 10 and 1e5 <= self.reynolds <= 1e6 and self.mach == 0.1):
            raise ValueError("Starter envelope: alpha=-2..10 degrees, Re=1e5..1e6, Mach=0.1")


@dataclass(frozen=True)
class SolverSettings:
    panels: int = 160
    iterations: int = 200
    timeout: float = 30.0
    ncrit: float = 9.0
    trip_upper: float = 1.0
    trip_lower: float = 1.0

    def __post_init__(self):
        # Keep equivalent caller values (for example timeout=30 and 30.0)
        # identical in request/cache keys and dataset provenance.
        for name in ("timeout", "ncrit", "trip_upper", "trip_lower"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Solver settings must be finite")
        if not (isinstance(self.panels, int) and 40 <= self.panels <= 240
                and isinstance(self.iterations, int) and self.iterations > 0
                and self.timeout > 0 and self.ncrit > 0
                and 0 <= self.trip_upper <= 1 and 0 <= self.trip_lower <= 1):
            raise ValueError("Invalid panel count, iterations, timeout or transition settings")


def parse_polar(text: str, alpha: float) -> dict:
    """Read only data after XFOIL's polar header, rejecting missing/invalid rows."""
    in_data = False
    for line in text.splitlines():
        if "alpha" in line and "CL" in line and "CD" in line and "CM" in line:
            in_data = True
            continue
        if not in_data:
            continue
        try:
            values = [float(token.replace("D", "E")) for token in line.split()]
        except ValueError:
            continue
        if len(values) >= 5 and abs(values[0] - alpha) <= 0.00051:
            if not np.isfinite(values[:5]).all() or values[2] <= 0:
                raise ValueError("Nonfinite coefficients or nonpositive drag")
            return {"CL": values[1], "CD": values[2], "CM": values[4]}
    raise ValueError("No converged polar row at requested angle")


class XFoilRunner:
    def __init__(self, executable=None, run_dir="data/runs", settings=None):
        requested = str(executable or os.environ.get("XFOIL_BIN", "xfoil"))
        found = shutil.which(requested)
        if not found:
            raise FileNotFoundError("XFOIL executable not found. Set XFOIL_BIN or pass executable=path.")
        self.executable = str(Path(found).resolve())
        self.solver_sha256 = hashlib.sha256(Path(found).read_bytes()).hexdigest()
        self.settings = settings or SolverSettings()
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(self, airfoil: Airfoil, conditions: Conditions, *, force=False) -> dict:
        """Return coefficients or a failure record. Cached failures require force=True to retry.

        Each uncached call is exactly one solver attempt; no hidden retries.
        """
        request = {"geometry": asdict(airfoil), "conditions": asdict(conditions),
                   "settings": asdict(self.settings), "solver_sha256": self.solver_sha256,
                   "geometry_version": "naca4-finite-te-101-v1", "runner_version": 1}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        cache = self.run_dir / f"{key}.json"
        if not force:
            # Older runs wrote an integral timeout as a JSON integer. Their
            # cache identity differs despite identical solver behaviour.
            cache_candidates = [cache]
            if self.settings.timeout.is_integer():
                legacy = {**request, "settings": {**request["settings"],
                                                  "timeout": int(self.settings.timeout)}}
                legacy_key = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
                if legacy_key != key:
                    cache_candidates.append(self.run_dir / f"{legacy_key}.json")
            for existing in cache_candidates:
                if existing.exists():
                    result = json.loads(existing.read_text())
                    return {**result, "cached": True}
        work = Path(tempfile.mkdtemp(prefix=f"{key[:12]}-", dir=self.run_dir))
        np.savetxt(work / "airfoil.dat", coordinates(airfoil), header="airfoil", comments="", fmt="%.10f")
        s = self.settings
        commands = (f"PLOP\nG\n\nLOAD airfoil.dat\nPPAR\nN {s.panels}\n\n\nPANE\n"
                    f"OPER\nVISC {conditions.reynolds:.12g}\nMACH {conditions.mach:.12g}\n"
                    f"VPAR\nN {s.ncrit}\nXTR {s.trip_upper} {s.trip_lower}\n\n"
                    f"ITER {s.iterations}\nPACC\npolar.txt\n\nALFA {conditions.alpha:.12g}\n"
                    "PACC\n\nQUIT\n")
        (work / "commands.in").write_text(commands)
        result = {"key": key, "geometry_id": airfoil.geometry_id, **asdict(airfoil),
                  **asdict(conditions), "status": "failed", "CL": None, "CD": None, "CM": None,
                  "cached": False, "run_directory": str(work), "request": request,
                  "executable": self.executable,
                  "started_at": datetime.now(timezone.utc).isoformat(),
                  "section_area": section_area(airfoil),
                  "coordinates_sha256": hashlib.sha256((work / "airfoil.dat").read_bytes()).hexdigest()}
        start = time.monotonic()
        try:
            with (work / "solver.log").open("w") as log:
                process = subprocess.run([self.executable], input=commands, text=True,
                                         stdout=log, stderr=subprocess.STDOUT, cwd=work,
                                         timeout=s.timeout, check=False,
                                         env={**os.environ, "LC_ALL": "C"})
            result["returncode"] = process.returncode
            if process.returncode != 0:
                raise ValueError(f"XFOIL exited with code {process.returncode}")
            result.update(parse_polar((work / "polar.txt").read_text(), conditions.alpha))
            result["status"] = "ok"
        except subprocess.TimeoutExpired:
            result["error"] = f"XFOIL exceeded {s.timeout:g} seconds"
        except (OSError, ValueError) as error:
            result["error"] = str(error)
        result["elapsed_seconds"] = time.monotonic() - start
        payload = json.dumps(result, indent=2, allow_nan=False)
        (work / "result.json").write_text(payload)
        # Atomic replacement prevents a partially written cache after interruption.
        with tempfile.NamedTemporaryFile(mode="w", dir=self.run_dir, delete=False) as temporary:
            temporary.write(payload)
        os.replace(temporary.name, cache)
        return result
