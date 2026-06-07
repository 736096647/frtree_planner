"""
Ellipsoid class for free space decomposition.

Original: decomp_geometry/ellipsoid.h
"""

import numpy as np
from typing import List, Tuple

from .data_types import epsilon, IDENTITY_2D, IDENTITY_3D


class Ellipsoid:
    """
    Ellipsoid defined by C matrix and d center: (x - d)^T C^{-T} C^{-1} (x - d) <= 1.

    In the original C++ code, C_ is such that the ellipsoid is {C * u + d : ||u|| <= 1}.
    So C * C^T = the covariance-like matrix.

    Original: template<int Dim> struct Ellipsoid
    """

    def __init__(self, C: np.ndarray = None, d: np.ndarray = None):
        """
        Args:
            C: Ellipsoid matrix (Dim x Dim)
            d: Center point (Dim,)
        """
        self.C_ = C if C is not None else None
        self.d_ = d if d is not None else None

    @property
    def dim(self) -> int:
        return self.C_.shape[0] if self.C_ is not None else 0

    @property
    def center(self) -> np.ndarray:
        return self.d_

    def dist(self, pt: np.ndarray) -> float:
        """
        Calculate distance metric to the center.
        Original: decimal_t dist(const Vecf<Dim>& pt) const

        dist = ||C^{-1} * (pt - d)||
        """
        # Solve C * x = (pt - d) for x, then compute norm
        x = np.linalg.solve(self.C_, pt - self.d_)
        return float(np.linalg.norm(x))

    def inside(self, pt: np.ndarray) -> bool:
        """
        Check if point is inside the ellipsoid (non-exclusive).

        Original: bool inside(const Vecf<Dim>& pt) const
        """
        return self.dist(pt) <= 1.0

    def points_inside(self, O: List[np.ndarray]) -> List[np.ndarray]:
        """
        Filter points that are inside the ellipsoid.

        Original: vec_Vecf<Dim> points_inside(const vec_Vecf<Dim> &O) const
        """
        if len(O) == 0:
            return []
        pts = np.asarray(O)
        # Vectorized distance computation
        diff = pts - self.d_
        # Solve C * x_i = diff_i for all points
        C_inv = np.linalg.inv(self.C_)
        x = diff @ C_inv.T  # (N, Dim) @ (Dim, Dim) = (N, Dim)
        dists = np.linalg.norm(x, axis=1)  # (N,)
        mask = dists <= 1.0
        return [O[i] for i in range(len(O)) if mask[i]]

    def closest_point(self, O: List[np.ndarray]) -> np.ndarray:
        """
        Find the closest point among O to the ellipsoid center.

        Original: Vecf<Dim> closest_point(const vec_Vecf<Dim> &O) const
        """
        if len(O) == 0:
            return np.zeros(self.dim)

        min_dist = float('inf')
        closest = None
        for pt in O:
            d = self.dist(pt)
            if d < min_dist:
                min_dist = d
                closest = pt
        return closest

    def closest_hyperplane(self, O: List[np.ndarray]) -> 'Hyperplane':
        """
        Find the closest hyperplane from the closest point.
        The hyperplane is tangent to the ellipsoid at the point nearest to the
        closest obstacle point.

        Original: Hyperplane<Dim> closest_hyperplane(const vec_Vecf<Dim> &O) const
        """
        from .polyhedron import Hyperplane

        closest_pt = self.closest_point(O)
        # n = C^{-1} * C^{-T} * (closest_pt - d)
        C_inv = np.linalg.inv(self.C_)
        n = C_inv @ C_inv.T @ (closest_pt - self.d_)
        n = n / np.linalg.norm(n)
        return Hyperplane(closest_pt, n)

    def sample(self, num: int) -> List[np.ndarray]:
        """
        Sample points along the contour of the ellipsoid.
        Only implemented for 2D.

        Original: template<int U = Dim> sample(int num) const (SFINAE for U==2)
        """
        if self.dim != 2:
            raise NotImplementedError("Sampling only implemented for 2D ellipsoids")

        pts = []
        dyaw = 2 * np.pi / num
        for i in range(num):
            yaw = i * dyaw
            pt = np.array([np.cos(yaw), np.sin(yaw)])
            pts.append(self.C_ @ pt + self.d_)
        return pts

    def volume(self) -> float:
        """Get ellipsoid volume (determinant of C)."""
        return float(np.linalg.det(self.C_))

    def get_C(self) -> np.ndarray:
        return self.C_

    def get_d(self) -> np.ndarray:
        return self.d_

    def __repr__(self):
        return f"Ellipsoid(dim={self.dim}, center={self.d_})"


# Type aliases matching original C++ code
Ellipsoid2D = Ellipsoid  # For dim=2
Ellipsoid3D = Ellipsoid  # For dim=3
