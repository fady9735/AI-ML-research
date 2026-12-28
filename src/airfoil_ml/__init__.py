"""Small, reproducible building blocks for two-dimensional airfoil research."""

from .geometry import Airfoil, coordinates
from .xfoil import Conditions, SolverSettings, XFoilRunner

__all__ = ["Airfoil", "coordinates", "Conditions", "SolverSettings", "XFoilRunner"]
