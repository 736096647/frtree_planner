"""
Decomposition base class — the foundation for all free space decomposition algorithms.

Original: decomp_util/decomp_base.h
"""

import numpy as np
from typing import List

from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polyhedron import Hyperplane, Polyhedron
from ..geometry.data_types import epsilon


class DecompBase:
    """
    Base class for free space decomposition.
    Provides common functionality for LineSegment and SeedDecomp.

    Original: template<int Dim> class DecompBase
    """

    def __init__(self, dim: int):
        self._dim = dim
        self.obs_: List[np.ndarray] = []        # Obstacle points
        self.ellipsoid_: Ellipsoid = None        # Output ellipsoid
        self.polyhedron_: Polyhedron = None      # Output polyhedron
        self.local_bbox_: np.ndarray = np.zeros(dim)  # Local bounding box

    @property
    def dim(self) -> int:
        return self._dim

    def set_local_bbox(self, bbox: np.ndarray):
        """
        Set local bounding box around the decomposition element.

        Original: void set_local_bbox(const Vecf<Dim>& bbox)
        """
        self.local_bbox_ = bbox

    def set_obs(self, obs: List[np.ndarray]):
        """
        Import obstacle points, filtered by local bounding box.

        Original: void set_obs(const vec_Vecf<Dim> &obs)
        """
        # Filter points inside local bbox
        if len(obs) == 0:
            self.obs_ = []
            return

        # Build a polyhedron from the local bounding box for filtering
        vs = self._make_local_bbox_polyhedron()
        if len(vs.hyperplanes()) > 0:
            self.obs_ = vs.points_inside(obs)
        else:
            self.obs_ = list(obs)

    def get_obs(self) -> List[np.ndarray]:
        return self.obs_

    def get_ellipsoid(self) -> Ellipsoid:
        return self.ellipsoid_

    def get_polyhedron(self) -> Polyhedron:
        return self.polyhedron_

    def dilate(self, radius: float = 0.0):
        """Inflate the element. Must be overridden by subclasses."""
        raise NotImplementedError("Subclasses must implement dilate()")

    def _add_local_bbox(self, Vs: Polyhedron):
        """
        Add local bounding box hyperplanes to the polyhedron.
        Must be overridden by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _add_local_bbox()")

    def _make_local_bbox_polyhedron(self) -> Polyhedron:
        """
        Create a Polyhedron from local_bbox_ for filtering obstacle points.
        This is a temporary polyhedron used only for filtering.
        """
        # This is a placeholder — subclasses will implement actual bbox logic
        return Polyhedron()

    def _find_polyhedron(self):
        """
        Find the polyhedron by iteratively adding hyperplanes that separate
        the ellipsoid from remaining obstacles.

        Original: void find_polyhedron()
        """
        Vs = Polyhedron()
        obs_remain = list(self.obs_)

        max_iters = 200
        for _iter in range(max_iters):
            if len(obs_remain) == 0:
                break
            # Find the hyperplane tangent to ellipsoid closest to an obstacle
            v = self.ellipsoid_.closest_hyperplane(obs_remain)
            Vs.add(v)

            # Keep only obstacles that are still inside the ellipsoid
            obs_tmp = []
            for pt in obs_remain:
                if v.signed_dist(pt) < 0:
                    obs_tmp.append(pt)

            # Safety: ensure progress
            if len(obs_tmp) == len(obs_remain):
                # Remove at least the closest point
                closest = self.ellipsoid_.closest_point(obs_remain)
                obs_tmp = [pt for pt in obs_remain
                           if not np.allclose(pt, closest, atol=1e-8)]
            obs_remain = obs_tmp

        self.polyhedron_ = Vs
