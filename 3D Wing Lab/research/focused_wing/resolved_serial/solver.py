"""Fixed-area OpenAeroStruct VLM with exact geometry and solver derivatives.

The old study's solver/source remains untouched. Reverse derivatives propagate
through OAS's declared component partials and its implicit circulation solve.
Forward evaluations, derivative batches and adjoint RHS solves have distinct
durable records; derivative work is never treated as a free forward call.
"""
import time
from types import MethodType, SimpleNamespace
import numpy as np
# Load the backend before numerical construction. Optional-import machinery can
# retain its caller's frame; importing in make_problem kept the first problem
# alive after suspension. Record this process-wide startup cost separately.
_backend_import_started = time.perf_counter()
import openmdao.api as om
from openaerostruct.aerodynamics.aero_groups import AeroPoint
from openaerostruct.aerodynamics.eval_mtx import EvalVelMtx
from openaerostruct.aerodynamics.get_vectors import GetVectors
BACKEND_IMPORT_SECONDS = time.perf_counter()-_backend_import_started

from airfoil_ml.wing.analysis import Flight
from airfoil_ml.wing.study.solver import BudgetExceeded
from .journal import Journal


FORWARD_EVALUATION_ROWS = 64


class _EvaluationInputs:
    def __init__(self, inputs, start, stop):
        self.inputs, self.start, self.stop = inputs, start, stop

    def __getitem__(self, name):
        value = self.inputs[name]
        return value if name == "alpha" else value[self.start:self.stop]


class _EvaluationOutputs:
    def __init__(self, outputs, start, stop):
        self.outputs, self.start, self.stop = outputs, start, stop

    def __getitem__(self, name):
        return self.outputs[name][self.start:self.stop]

    def __setitem__(self, name, value):
        # OAS assigns scalar zero, arrays, augmented sums, and a reversed-span
        # view. All must write into the actual OpenMDAO output, not replace a
        # temporary mapping entry or resize its evaluation-row slice.
        self.outputs[name][self.start:self.stop] = value


def _forward_velocity_matrix_compute(component, inputs, outputs):
    """Run the installed OAS arithmetic on bounded independent row views.

    Each evaluation point receives every source panel and its symmetric/ground
    images. Only the number of independent evaluation rows processed together
    changes; no mesh, physical term, coefficient, or summation is removed.
    """
    count = component.options["num_eval_points"]
    for start in range(0, count, FORWARD_EVALUATION_ROWS):
        stop = min(start+FORWARD_EVALUATION_ROWS, count)
        proxy = SimpleNamespace(options={"surfaces": component.options["surfaces"],
            "eval_name": component.options["eval_name"], "num_eval_points": stop-start})
        EvalVelMtx.compute(proxy, _EvaluationInputs(inputs, start, stop),
                          _EvaluationOutputs(outputs, start, stop))


def _forward_velocity_matrix_setup(component):
    """Keep OAS's I/O and compute; skip its unused sparse derivative indices.

    EvalVelMtx builds its quadratic COO patterns in setup, before OpenMDAO's
    derivatives=False can avoid Jacobian allocation. The forward compute uses
    only options and I/O, so no derivative setup is needed for these instances.
    """
    component.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])
    eval_name = component.options["eval_name"]
    count = component.options["num_eval_points"]
    for surface in component.options["surfaces"]:
        nx, ny = surface["mesh"].shape[:2]
        actual_nx = 2*nx if surface.get("groundplane", False) else nx
        actual_ny = 2*ny-1 if surface["symmetry"] else ny
        component.add_input(f"{surface['name']}_{eval_name}_vectors",
                            shape=(count, actual_nx, actual_ny, 3), units="m")
        component.add_output(f"{surface['name']}_{eval_name}_vel_mtx",
                             shape=(count, nx-1, ny-1, 3), units="1/m")


def _forward_get_vectors_setup(component):
    """Keep GetVectors I/O without constructing unused quadratic COO indices."""
    count = component.options["num_eval_points"]
    eval_name = component.options["eval_name"]
    component.add_input(eval_name, val=np.zeros((count, 3)), units="m")
    for surface in component.options["surfaces"]:
        nx, ny = surface["mesh"].shape[:2]
        actual_nx = 2*nx if surface.get("groundplane", False) else nx
        actual_ny = 2*ny-1 if surface["symmetry"] else ny
        component.add_input(f"{surface['name']}_vortex_mesh",
                            val=np.zeros((actual_nx, actual_ny, 3)), units="m")
        component.add_output(f"{surface['name']}_{eval_name}_vectors",
                             val=np.ones((count, actual_nx, actual_ny, 3)), units="m")


def _forward_only_setup(point):
    """Install an instance-local adapter as OAS adds nested subsystems.

    No OAS class or module is mutated: another problem created in the same
    process, including one using exact derivatives, keeps the original setup.
    """
    def adapt(group):
        original_add = group.add_subsystem

        def add_subsystem(name, subsystem, *args, **kwargs):
            if isinstance(subsystem, EvalVelMtx):
                subsystem.setup = MethodType(_forward_velocity_matrix_setup, subsystem)
                subsystem.compute = MethodType(_forward_velocity_matrix_compute, subsystem)
            elif isinstance(subsystem, GetVectors):
                subsystem.setup = MethodType(_forward_get_vectors_setup, subsystem)
            elif isinstance(subsystem, om.Group):
                adapt(subsystem)
            return original_add(name, subsystem, *args, **kwargs)

        group.add_subsystem = add_subsystem

    adapt(point)
    return point


def mesh_and_jacobian(settings, mesh, taper, twist):
    ns, nc = mesh
    f = ((1+np.cos(np.linspace(0, np.pi, ns+1)))/2)[None, :]
    x = ((1-np.cos(np.linspace(0, np.pi, nc+1)))/2)[:, None]
    yc = np.where(x < .4, .02/.4**2*(.8*x-x*x), .02/.6**2*(.2+.8*x-x*x))
    root = 2*settings.area_m2/(settings.span_m*(1+taper))
    dr = -root/(1+taper)
    chord = root*(1-f+taper*f)
    dc = dr*(1-f+taper*f)+root*f
    theta = twist*f*np.pi/180
    c, s = np.cos(theta), np.sin(theta)
    a, b = (x-.25)*c+yc*s, -(x-.25)*s+yc*c
    points = np.stack([.25*root+chord*a, np.broadcast_to(-settings.span_m*f/2, a.shape), chord*b], axis=2)
    dtaper = np.stack([.25*dr+dc*a, np.zeros_like(a), dc*b], axis=2)
    dtwist = np.stack([chord*b*f*np.pi/180, np.zeros_like(a), -chord*a*f*np.pi/180], axis=2)
    return points, dtaper, dtwist


def make_problem(settings, mesh, enable_derivatives=True):
    class Geometry(om.ExplicitComponent):
        def setup(self):
            self.add_input("taper", .6)
            self.add_input("twist", -2., units="deg")
            self.add_output("mesh", mesh_and_jacobian(settings, mesh, .6, -2)[0], units="m")
            self.declare_partials("mesh", ["taper", "twist"])

        def compute(self, inputs, outputs):
            outputs["mesh"] = mesh_and_jacobian(settings, mesh, inputs["taper"].item(), inputs["twist"].item())[0]

        def compute_partials(self, inputs, partials):
            _, dt, dw = mesh_and_jacobian(settings, mesh, inputs["taper"].item(), inputs["twist"].item())
            partials["mesh", "taper"] = dt.reshape(-1, 1)
            partials["mesh", "twist"] = dw.reshape(-1, 1)

    class FixedDrag(om.ExplicitComponent):
        def setup(self):
            self.add_input("CDi", .01)
            self.add_input("area", settings.area_m2, units="m**2")
            self.add_output("CD", .01)
            self.declare_partials("CD", ["CDi", "area"])

        def compute(self, inputs, outputs):
            outputs["CD"] = inputs["CDi"]*inputs["area"]/settings.area_m2

        def compute_partials(self, inputs, partials):
            partials["CD", "CDi"] = inputs["area"]/settings.area_m2
            partials["CD", "area"] = inputs["CDi"]/settings.area_m2

    flight = Flight()
    surface = dict(name="wing", symmetry=True, S_ref_type="projected",
                   mesh=mesh_and_jacobian(settings, mesh, .6, -2)[0], CL0=0., CD0=0.,
                   with_viscous=False, with_wave=False, k_lam=0., c_max_t=.3,
                   t_over_c_cp=np.array([.12, .12]))
    p = om.Problem(reports=False)
    iv = om.IndepVarComp()
    for name, value, units in (("taper", .6, None), ("twist", -2., "deg"), ("alpha", 4., "deg"),
        ("v", flight.speed, "m/s"), ("rho", flight.density, "kg/m**3"), ("Mach_number", .1, None),
        ("re", flight.density*flight.speed/flight.viscosity, "1/m"), ("S_ref_total", settings.area_m2, "m**2"),
        ("cg", np.array([.075, 0., 0.]), "m")):
        iv.add_output(name, val=value, units=units)
    p.model.add_subsystem("inputs", iv, promotes=["*"])
    p.model.add_subsystem("geometry", Geometry(), promotes_inputs=["taper", "twist"])
    point = AeroPoint(surfaces=[surface], user_specified_Sref=True)
    if not enable_derivatives:
        point = _forward_only_setup(point)
    p.model.add_subsystem("point", point,
        promotes_inputs=["v", "alpha", "rho", "Mach_number", "re", "S_ref_total", "cg"])
    p.model.connect("geometry.mesh", "point.wing.def_mesh")
    p.model.connect("geometry.mesh", "point.aero_states.wing_def_mesh")
    p.model.add_subsystem("fixed_drag", FixedDrag())
    p.model.connect("point.wing_perf.CDi", "fixed_drag.CDi")
    p.model.connect("point.wing.S_ref", "fixed_drag.area")
    # Public forward mode also prevents OpenMDAO from building reverse transfer
    # index arrays that a derivative-disabled problem can never use.
    p.setup(mode="rev" if enable_derivatives else "fwd", derivatives=enable_derivatives)
    if not enable_derivatives:
        # OAS declares large COO Jacobian patterns during component setup, even
        # when OpenMDAO's public derivative allocation flag is false. Forward
        # runs do not consume those declarations; release them before final setup.
        # Analytic optimisation retains the complete derivative graph unchanged.
        for component in p.model.system_iter(recurse=True, include_self=True):
            patterns = getattr(component, "_declared_partials_patterns", None)
            if patterns is not None:
                patterns.clear()
    return p


class GradientVLM:
    def __init__(self, settings, mesh, budget, journal, derivative_limit=100000, enable_derivatives=None, lazy=False):
        self.settings, self.mesh, self.budget = settings, tuple(mesh), budget
        self.journal, self.derivative_limit = journal, derivative_limit
        self.cache, self.gradient_cache, self.history, self.cache_hits = {}, {}, [], 0
        self.derivative_calls, self.adjoint_solves, self.derivative_seconds = 0, 0, 0.
        self.enable_derivatives = derivative_limit != 0 if enable_derivatives is None else enable_derivatives
        self.problem, self.current_key, self._original_linear_solve = None, None, None
        if not lazy:
            self.resume()

    def resume(self):
        """Materialise this solver's own numerical problem when required."""
        if self.problem is not None:
            return
        problem = make_problem(self.settings, self.mesh, self.enable_derivatives)
        implicit = problem.model.point.aero_states.solve_matrix
        original = implicit.solve_linear
        def tracked_solve(*args, **kwargs):
            token = self.journal.begin("adjoint_rhs", {"mesh": list(self.mesh)})
            tick = time.perf_counter()
            self.adjoint_solves += 1
            try:
                value = original(*args, **kwargs)
                self.journal.finish(token, {"status": "success", "elapsed_seconds": time.perf_counter()-tick})
                return value
            except BaseException as exc:
                self.journal.finish(token, {"status": "failure", "elapsed_seconds": time.perf_counter()-tick,
                                       "error": f"{type(exc).__name__}: {exc}"})
                raise
        implicit.solve_linear = tracked_solve
        self.problem, self._original_linear_solve = problem, original

    def suspend(self):
        """Release numerical arrays while retaining private results and accounting."""
        self.current_key = None
        if self.problem is None:
            return
        problem, original = self.problem, self._original_linear_solve
        self.problem, self._original_linear_solve = None, None
        problem.model.point.aero_states.solve_matrix.solve_linear = original
        problem.cleanup()

    def run(self, design, alpha):
        design, alpha = tuple(map(float, design)), float(alpha)
        unit = self.settings.normalise(design)
        if not np.isfinite([*unit, alpha]).all() or np.any(unit < -1e-12) or np.any(unit > 1+1e-12):
            raise ValueError("Invalid design")
        if not self.settings.alpha_bounds_deg[0] <= alpha <= self.settings.alpha_bounds_deg[1]:
            raise ValueError("Invalid incidence")
        key = (*design, alpha)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if self.budget.calls >= self.budget.limit:
            raise BudgetExceeded("Forward evaluation cap exhausted")
        entry = {"design": list(design), "alpha_deg": alpha, "mesh": list(self.mesh)}
        token = self.journal.begin("forward", entry)
        entry["attempt_id"] = token
        self.budget.attempt()
        tick = time.perf_counter()
        # Input mutation invalidates the live state even if execution then fails.
        self.current_key = None
        try:
            # Lazy allocation happens after the durable start and is charged to
            # this forward attempt's time, including failed problem setup.
            self.resume()
            self.problem.set_val("taper", design[0])
            self.problem.set_val("twist", design[1], units="deg")
            self.problem.set_val("alpha", alpha, units="deg")
            self.problem.run_model()
            scalar = lambda name: float(np.asarray(self.problem.get_val(name)).item())
            raw = {**entry, "CL": scalar("point.CL"), "CD_induced": scalar("fixed_drag.CD"),
                   "mesh_area_m2": scalar("point.wing.S_ref"), "reference_area_m2": self.settings.area_m2}
            if not np.isfinite([raw["CL"], raw["CD_induced"]]).all() or raw["CD_induced"] <= 0:
                raise ValueError("Invalid solver output")
            outcome = {"status": "success", "result": raw, "elapsed_seconds": time.perf_counter()-tick}
            self.journal.finish(token, outcome)
            self.cache[key], self.current_key = raw, key
            self.history.append({**entry, **outcome})
            return raw
        except BaseException as exc:
            outcome = {"status": "failure", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter()-tick}
            self.journal.finish(token, outcome)
            self.history.append({**entry, **outcome})
            raise

    def derivatives(self, design, alpha):
        if not self.enable_derivatives:
            raise ValueError("Derivative allocation is disabled for this forward-only solver")
        key = (*map(float, design), float(alpha))
        if key in self.gradient_cache:
            return self.gradient_cache[key]
        if self.derivative_calls >= self.derivative_limit:
            raise BudgetExceeded("Derivative evaluation cap exhausted")
        if self.current_key != key:
            # A cached scalar cannot stand in for the live implicit-system state.
            self.cache.pop(key, None)
            self.run(design, alpha)
        token = self.journal.begin("derivative_batch", {"design": list(design), "alpha_deg": float(alpha), "mesh": list(self.mesh)})
        self.derivative_calls += 1
        tick = time.perf_counter()
        try:
            totals = self.problem.compute_totals(of=["point.CL", "fixed_drag.CD"], wrt=["taper", "twist", "alpha"])
            result = {name: [float(totals[out, var].item()) for var in ("taper", "twist", "alpha")]
                      for name, out in (("CL", "point.CL"), ("CD_induced", "fixed_drag.CD"))}
            if not np.isfinite(list(result.values())).all():
                raise ValueError("Invalid derivative")
            self.journal.finish(token, {"status": "success", "result": result, "elapsed_seconds": time.perf_counter()-tick})
            self.gradient_cache[key] = result
            return result
        except BaseException as exc:
            self.journal.finish(token, {"status": "failure", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter()-tick})
            raise
        finally:
            self.derivative_seconds += time.perf_counter()-tick

    def close(self):
        self.suspend()
