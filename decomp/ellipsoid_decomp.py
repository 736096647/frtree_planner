"""
EllipsoidDecomp: dilate a path into a sequence of ellipsoids and polyhedrons (a Safe Flight Corridor).

Original: decomp_util/ellipsoid_decomp.h
"""

import numpy as np
from typing import List

from .line_segment import LineSegment
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polyhedron import Polyhedron, Hyperplane, LinearConstraint


class EllipsoidDecomp:
    """
    Decompose free space along a path into ellipsoids and polyhedrons.
    Each segment of the path is dilated via LineSegment.

    Original: template<int Dim> class EllipsoidDecomp
    """

    def __init__(self, origin: np.ndarray = None, dim_vec: np.ndarray = None):
        """
        Args:
            origin: Global bounding box origin (Dim,)
            dim_vec: Global bounding box dimensions (Dim,)
        """
        if origin is not None and dim_vec is not None:
            self.global_bbox_min_ = origin
            self.global_bbox_max_ = origin + dim_vec
        else:
            self.global_bbox_min_ = None
            self.global_bbox_max_ = None

        self.obs_: List[np.ndarray] = []
        self.path_: List[np.ndarray] = []
        self.ellipsoids_: List[Ellipsoid] = []
        self.polyhedrons_: List[Polyhedron] = []
        self.lines_: List[LineSegment] = []
        self.local_bbox_: np.ndarray = None

    def set_obs(self, obs: List[np.ndarray]):
        """Set obstacle points."""
        self.obs_ = obs

    def set_local_bbox(self, bbox: np.ndarray):
        """Set local bounding box for each line segment."""
        self.local_bbox_ = bbox

    def get_path(self) -> List[np.ndarray]:
        """Get the path used for dilations."""
        return self.path_

    def get_polyhedrons(self) -> List[Polyhedron]:
        """Get the Safe Flight Corridor polyhedrons."""
        return self.polyhedrons_

    def get_ellipsoids(self) -> List[Ellipsoid]:
        """Get the ellipsoids."""
        return self.ellipsoids_

    def get_constraints(self) -> List[LinearConstraint]:
        """
        Get the constraints of SFC as Ax <= b.
        Each constraint uses the midpoint of the path segment as interior point.

        Original: vec_E<LinearConstraint<Dim>> get_constraints() const
        """
        constraints = []
        for i in range(len(self.polyhedrons_)):
            pt = (self.path_[i] + self.path_[i + 1]) / 2.0
            lc = LinearConstraint(pt, self.polyhedrons_[i].hyperplanes())
            constraints.append(lc)
        return constraints

    def dilate(self, path: List[np.ndarray], offset_x: float = 0.0):
        """
        Decomposition thread: dilate each segment of the path.

        Original: void dilate(const vec_Vecf<Dim> &path, double offset_x = 0)
        """
        N = len(path) - 1
        self.lines_ = []
        self.ellipsoids_ = []
        self.polyhedrons_ = []

        dim = len(path[0])

        for i in range(N):
            line = LineSegment(path[i], path[i + 1])
            if self.local_bbox_ is not None:
                line.set_local_bbox(self.local_bbox_)
            else:
                line.set_local_bbox(np.zeros(dim))
            line.set_obs(self.obs_)
            line.dilate(offset_x)

            self.lines_.append(line)
            self.ellipsoids_.append(line.get_ellipsoid())
            self.polyhedrons_.append(line.get_polyhedron())

        self.path_ = path

        # Add global bounding box
        if (self.global_bbox_min_ is not None and
            (np.linalg.norm(self.global_bbox_min_) > 0 or
             np.linalg.norm(self.global_bbox_max_) > 0)):
            for poly in self.polyhedrons_:
                self._add_global_bbox(poly)

    def _add_global_bbox(self, Vs: Polyhedron):
        """Add global bounding box hyperplanes."""
        from ..geometry.polyhedron import Hyperplane

        gb_min = self.global_bbox_min_
        gb_max = self.global_bbox_max_
        dim = len(gb_min)

        if dim == 2:
            # X bounds
            Vs.add(Hyperplane(np.array([gb_max[0], 0.0]),
                              np.array([1.0, 0.0])))
            Vs.add(Hyperplane(np.array([gb_min[0], 0.0]),
                              np.array([-1.0, 0.0])))
            # Y bounds
            Vs.add(Hyperplane(np.array([0.0, gb_max[1]]),
                              np.array([0.0, 1.0])))
            Vs.add(Hyperplane(np.array([0.0, gb_min[1]]),
                              np.array([0.0, -1.0])))
        elif dim == 3:
            # Z bounds
            Vs.add(Hyperplane(np.array([0.0, 0.0, gb_max[2]]),
                              np.array([0.0, 0.0, 1.0])))
            Vs.add(Hyperplane(np.array([0.0, 0.0, gb_min[2]]),
                              np.array([0.0, 0.0, -1.0])))
            # X bounds
            Vs.add(Hyperplane(np.array([gb_max[0], 0.0, 0.0]),
                              np.array([1.0, 0.0, 0.0])))
            Vs.add(Hyperplane(np.array([gb_min[0], 0.0, 0.0]),
                              np.array([-1.0, 0.0, 0.0])))
            # Y bounds
            Vs.add(Hyperplane(np.array([0.0, gb_max[1], 0.0]),
                              np.array([0.0, 1.0, 0.0])))
            Vs.add(Hyperplane(np.array([0.0, gb_min[1], 0.0]),
                              np.array([0.0, -1.0, 0.0])))


# Type aliases
EllipsoidDecomp2D = EllipsoidDecomp
EllipsoidDecomp3D = EllipsoidDecomp
