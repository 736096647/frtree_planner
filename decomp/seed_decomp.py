"""
SeedDecomp: dilate a seed point into a polyhedron.

Original: decomp_util/seed_decomp.h
"""

import numpy as np

from .decomp_base import DecompBase
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polyhedron import Hyperplane, Polyhedron


class SeedDecomp(DecompBase):
    """
    Dilate a seed point into an ellipsoid and polyhedron in free space.

    Original: template<int Dim> class SeedDecomp : public DecompBase<Dim>
    """

    def __init__(self, p: np.ndarray = None):
        """
        Args:
            p: Seed point position (Dim,)
        """
        if p is not None:
            dim = len(p)
            super().__init__(dim)
            self.p_ = p.copy()
        else:
            super().__init__(0)
            self.p_ = None

    def get_seed(self) -> np.ndarray:
        """Get the seed center position."""
        return self.p_

    def dilate(self, radius: float):
        """
        Inflate the seed point with a sphere.

        Original: void dilate(decimal_t radius)
        """
        # Create spherical ellipsoid centered at p_
        C = radius * np.eye(self.dim, dtype=np.float64)
        self.ellipsoid_ = Ellipsoid(C, self.p_)

        # Find polyhedron from obstaces
        self._find_polyhedron()

        # Add local bounding box
        self._add_local_bbox(self.polyhedron_)

    def _add_local_bbox(self, Vs: Polyhedron):
        """
        Add local bounding box hyperplanes around the seed point.

        Original: void add_local_bbox(Polyhedron<Dim> &Vs)
        """
        if np.linalg.norm(self.local_bbox_) == 0:
            return

        dim = self.dim

        # Direction axes (x, y, z)
        dir_x = np.zeros(dim)
        dir_x[0] = 1.0
        dir_y = np.zeros(dim)
        dir_y[1] = 1.0

        # Along y (horizontal perpendicular)
        pp1 = self.p_ + dir_y * self.local_bbox_[1]
        pp2 = self.p_ - dir_y * self.local_bbox_[1]
        Vs.add(Hyperplane(pp1, dir_y))
        Vs.add(Hyperplane(pp2, -dir_y))

        # Along x
        pp3 = self.p_ + dir_x * self.local_bbox_[0]
        pp4 = self.p_ - dir_x * self.local_bbox_[0]
        Vs.add(Hyperplane(pp3, dir_x))
        Vs.add(Hyperplane(pp4, -dir_x))

        # Along z (for 3D)
        if dim > 2:
            dir_z = np.zeros(dim)
            dir_z[2] = 1.0
            pp5 = self.p_ + dir_z * self.local_bbox_[2]
            pp6 = self.p_ - dir_z * self.local_bbox_[2]
            Vs.add(Hyperplane(pp5, dir_z))
            Vs.add(Hyperplane(pp6, -dir_z))


# Type aliases
SeedDecomp2D = SeedDecomp
SeedDecomp3D = SeedDecomp
