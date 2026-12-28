"""Continuous NACA four-digit geometry; all lengths normalised by chord."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class Airfoil:
    m: float = 0.02
    p: float = 0.4
    t: float = 0.12

    def __post_init__(self):
        for name in ("m", "p", "t"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not np.isfinite([self.m, self.p, self.t]).all():
            raise ValueError("Airfoil parameters must be finite")
        if not (0 <= self.m <= 0.06 and 0.2 <= self.p <= 0.7 and 0.08 <= self.t <= 0.18):
            raise ValueError("Expected m=0..0.06, p=0.2..0.7, t=0.08..0.18 (chord fractions)")
        if self.m == 0:
            object.__setattr__(self, "p", 0.4)

    @property
    def geometry_id(self):
        values = [float(self.m), float(self.p), float(self.t)]
        return hashlib.sha256(json.dumps(values).encode()).hexdigest()[:20]


def coordinates(airfoil: Airfoil, points_per_side: int = 101) -> np.ndarray:
    """Upper trailing edge -> leading edge -> lower trailing edge; finite TE."""
    if not isinstance(points_per_side, int) or not 21 <= points_per_side <= 151:
        raise ValueError("points_per_side must be an integer between 21 and 151")
    m, p, t = airfoil.m, airfoil.p, airfoil.t
    x = (1 - np.cos(np.linspace(0, np.pi, points_per_side))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1015 * x**4)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                  m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    slope = np.where(x < p, 2 * m / p**2 * (p - x),
                     2 * m / (1 - p)**2 * (p - x))
    theta = np.arctan(slope)
    upper = np.column_stack((x - yt * np.sin(theta), yc + yt * np.cos(theta)))
    lower = np.column_stack((x + yt * np.sin(theta), yc - yt * np.cos(theta)))
    return np.vstack((upper[::-1], lower[1:]))


def section_area(airfoil: Airfoil) -> float:
    """Cross-sectional area / chord², not wing planform area."""
    xy = coordinates(airfoil)
    return float(abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1))
                     - np.dot(xy[:, 1], np.roll(xy[:, 0], 1))) / 2)
