"""Bounded warm secant lift matching, with real residual checks and fallback."""
import numpy as np
from scipy.optimize import brentq


class LiftMatcher:
    def __init__(self, settings, solver):
        self.settings, self.solver = settings, solver
        self.cache, self.last, self.slope = {}, None, .087

    def evaluate(self, design, target, alpha_hint=None):
        key = (*map(float, design), float(target))
        if key in self.cache:
            return self.cache[key]
        if not min(self.settings.lift_levels) <= target <= max(self.settings.lift_levels):
            raise ValueError("Lift target outside the study domain")
        low, high = self.settings.alpha_bounds_deg
        hint = alpha_hint if alpha_hint is not None else (4. if self.last is None else
                self.last["alpha_deg"]+(target-self.last["CL"])/self.slope)
        local = {}
        def run(alpha):
            alpha = float(np.clip(alpha, low, high))
            if alpha in local:
                return local[alpha]
            if len(local) >= self.settings.trim_max_calls:
                raise ValueError("Bounded lift matching exhausted its evaluations")
            local[alpha] = self.solver.run(design, alpha)
            return local[alpha]
        first = run(hint)
        raw = first
        if abs(first["CL"]-target) > self.settings.lift_tolerance:
            second = run(first["alpha_deg"]+(target-first["CL"])/self.slope)
            raw = second
            da = second["alpha_deg"]-first["alpha_deg"]
            if abs(da) > 1e-12:
                slope = (second["CL"]-first["CL"])/da
                if np.isfinite(slope) and slope > 0:
                    self.slope = float(slope)
            previous = first
            for _ in range(2):
                if abs(raw["CL"]-target) <= self.settings.lift_tolerance:
                    break
                da = raw["alpha_deg"]-previous["alpha_deg"]
                if abs(da) > 1e-12:
                    slope = (raw["CL"]-previous["CL"])/da
                    if np.isfinite(slope) and slope > 0:
                        self.slope = float(slope)
                previous, raw = raw, run(raw["alpha_deg"]+(target-raw["CL"])/self.slope)
            if abs(raw["CL"]-target) > self.settings.lift_tolerance:
                a, b = run(low), run(high)
                if (a["CL"]-target)*(b["CL"]-target) > 0:
                    raise ValueError("Lift target is unreachable inside incidence bounds")
                class Matched(Exception):
                    pass
                def residual(alpha):
                    nonlocal raw
                    raw = run(alpha)
                    if abs(raw["CL"]-target) <= self.settings.lift_tolerance:
                        raise Matched
                    return raw["CL"]-target
                try:
                    alpha = brentq(residual, low, high, xtol=1e-7)
                    raw = run(alpha)
                except Matched:
                    pass
        if abs(raw["CL"]-target) > self.settings.lift_tolerance:
            raise ValueError("Lift residual failed verification")
        self.last = raw
        self.cache[key] = {**raw, "target_CL": float(target)}
        return self.cache[key]
