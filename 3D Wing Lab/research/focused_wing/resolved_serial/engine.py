"""Repeated comparisons, sharing no numerical cache between competitors."""
import gc
import time
import numpy as np
from scipy.optimize import minimize

from airfoil_ml.wing.study.solver import Budget, BudgetExceeded
from research.focused_wing.followup.run import predicted_optimum
from .journal import Journal
from .matching import LiftMatcher
from .solver import GradientVLM


class State:
    def __init__(self, settings, config, reference_mesh, journal_folder, method, seed):
        self.settings, self.config, self.method, self.seed = settings, config, method, seed
        self.journal = Journal(journal_folder, {"phase":"benchmark", "method":method, "seed":seed})
        self.budget = Budget(10000000, self.journal.counts.get("forward", 0))
        self.coarse = None if method == "baseline" else GradientVLM(settings, config["search_mesh"], self.budget, self.journal,
            enable_derivatives=method == "direct_adjoint", lazy=True)
        self.fine = GradientVLM(settings, reference_mesh, self.budget, self.journal, derivative_limit=0, lazy=True)
        self.coarse_match = None if self.coarse is None else LiftMatcher(settings, self.coarse)
        self.fine_match = LiftMatcher(settings, self.fine)
        self.previous_design = None
        self.restore_seconds = 0.

    def restore(self, record):
        if record.get("best") and record["status"] == "verified":
            self.previous_design = record["best"]["design"]
        for solver, entries in ((self.coarse, record.get("coarse_attempts", [])),
                                 (self.fine, record.get("fine_attempts", []))):
            if solver is None:
                continue
            for e in entries:
                if e["status"] == "success":
                    r = e["result"]
                    solver.cache[(*r["design"], r["alpha_deg"])] = r
        if record.get("fine_slope"):
            self.fine_match.slope = record["fine_slope"]
        if self.coarse_match is not None and record.get("coarse_slope"):
            self.coarse_match.slope = record["coarse_slope"]

    def close(self):
        if self.coarse is not None:
            self.coarse.close()
        self.fine.close()

    def suspend(self):
        """Release numerical arrays; retain this competitor's private caches.

        Include release/collection in request timing. On the next uncached
        evaluation the solver builds a fresh problem with the same settings.
        """
        if self.coarse is not None:
            self.coarse.suspend()
        self.fine.suspend()
        gc.collect()


def search(state, target, index, model=None):
    settings, config, method = state.settings, state.config, state.method
    seed = state.seed+1009*index
    j = state.journal
    j.context = {"phase":"benchmark", "method":method, "seed":state.seed, "request_index":index}
    before_f = state.budget.calls
    before_d = 0 if state.coarse is None else state.coarse.derivative_calls
    before_a = 0 if state.coarse is None else state.coarse.adjoint_solves
    coarse_n = 0 if state.coarse is None else len(state.coarse.history)
    fine_n = len(state.fine.history)
    start = time.perf_counter()
    best, baseline, verified, diagnostics = None, None, None, {}
    cap = config["forward_cap_per_request"]
    state.budget.limit = before_f+cap-settings.trim_max_calls
    if state.coarse is not None:
        state.coarse.derivative_limit = before_d+config["derivative_cap_per_request"]
    try:
        if method == "baseline":
            best = {"design":list(settings.baseline), "alpha_deg":4.}
        else:
            baseline = state.coarse_match.evaluate(settings.baseline, target)
            best = baseline
            def matched(design):
                nonlocal best
                raw = state.coarse_match.evaluate(design, target)
                if raw["CD_induced"] < best["CD_induced"]:
                    best = raw
                return raw
            try:
                if method in ("direct_adjoint", "direct_fd"):
                    initial_design = state.previous_design
                    if initial_design is None:
                        initial_design = settings.design(np.random.default_rng(seed).uniform(0, 1, 2))
                    initial = matched(initial_design)
                    lo, hi = settings.alpha_bounds_deg
                    scales = np.array([settings.taper_bounds[1]-settings.taper_bounds[0],
                                       settings.twist_bounds_deg[1]-settings.twist_bounds_deg[0], hi-lo])
                    def physical(unit):
                        unit = np.clip(unit, 0, 1)
                        return settings.design(unit[:2]), float(lo+unit[2]*(hi-lo))
                    def evaluate(unit):
                        nonlocal best
                        design, alpha = physical(unit)
                        raw = state.coarse.run(design, alpha)
                        if abs(raw["CL"]-target) <= settings.lift_tolerance and raw["CD_induced"] < best["CD_induced"]:
                            best = {**raw, "target_CL":target}
                        return raw
                    def gradient(unit, output, multiplier):
                        design, alpha = physical(unit)
                        return np.asarray(state.coarse.derivatives(design, alpha)[output])*scales*multiplier
                    constraint = {"type":"eq", "fun":lambda u:(evaluate(u)["CL"]-target)*10}
                    kwargs = {}
                    if method == "direct_adjoint":
                        kwargs["jac"] = lambda u:gradient(u, "CD_induced", 1e4)
                        constraint["jac"] = lambda u:gradient(u, "CL", 10)
                    initial_unit = np.r_[settings.normalise(initial_design), (initial["alpha_deg"]-lo)/(hi-lo)]
                    result = minimize(lambda u:evaluate(u)["CD_induced"]*1e4, initial_unit,
                         method="SLSQP", bounds=[(0,1)]*3, constraints=[constraint],
                         options={"ftol":1e-8, "maxiter":60, "eps":1e-4}, **kwargs)
                    diagnostics = {"success":bool(result.success), "message":str(result.message),
                                   "warm_started":state.previous_design is not None, "iterations":int(result.nit)}
                else:
                    if model is None:
                        raise ValueError("Missing frozen model")
                    result = predicted_optimum(settings, model, target, seed)
                    diagnostics = {"success":bool(result.success), "message":str(result.message), "nfev":int(result.nfev)}
                    if result.fun >= 1e6:
                        raise ValueError("No feasible surrogate prediction")
                    matched(settings.design(result.x))
            except BudgetExceeded as exc:
                diagnostics["search_budget_exhausted"] = str(exc)
        state.budget.limit = before_f+cap
        # The search no longer needs its live coarse arrays. Keep its private
        # results but release the problem before allocating fine verification.
        if state.coarse is not None:
            state.coarse.suspend()
            gc.collect()
        verified = state.fine_match.evaluate(best["design"], target, best["alpha_deg"])
        if abs(verified["CL"]-target) > settings.lift_tolerance:
            raise ValueError("Independent fine-mesh lift verification failed")
        state.previous_design = best["design"]
        status = "verified"
    except Exception as exc:
        status = "failed"
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
    state.suspend()
    coarse_attempts = [] if state.coarse is None else state.coarse.history[coarse_n:]
    fine_attempts = state.fine.history[fine_n:]
    forward = state.budget.calls-before_f
    if forward != len(coarse_attempts)+len(fine_attempts):
        raise AssertionError("Forward history does not match the durable attempt counter")
    result = {"method":method, "replicate_seed":state.seed, "request_index":index, "target_CL":target,
              "status":status, "baseline":baseline, "best":best, "verification":verified,
              "diagnostics":diagnostics, "forward_calls":forward,
              "derivative_batches":0 if state.coarse is None else state.coarse.derivative_calls-before_d,
              "adjoint_rhs_solves":0 if state.coarse is None else state.coarse.adjoint_solves-before_a,
              "coarse_attempts":coarse_attempts, "fine_attempts":fine_attempts,
              "fine_slope":state.fine_match.slope,
              "coarse_slope":None if state.coarse_match is None else state.coarse_match.slope,
              "elapsed_seconds":time.perf_counter()-start,
              "failed_forward_attempts":sum(a["status"] == "failure" for a in coarse_attempts+fine_attempts),
              "fine_mesh":list(state.fine.mesh)}
    return result
