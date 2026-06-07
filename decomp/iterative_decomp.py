"""
IterativeDecomp: iteratively decompose free space with path simplification.

Original: decomp_util/iterative_decomp.h
"""

import numpy as np
from typing import List

from .ellipsoid_decomp import EllipsoidDecomp
from ..geometry.polyhedron import Polyhedron


class IterativeDecomp(EllipsoidDecomp):
    """
    Iteratively calls EllipsoidDecomp to form a safer Safe Flight Corridor.
    The path is simplified after each iteration to remove redundant waypoints.

    Original: template<int Dim> class IterativeDecomp : public EllipsoidDecomp<Dim>
    """

    def __init__(self, origin: np.ndarray = None, dim_vec: np.ndarray = None):
        super().__init__(origin, dim_vec)

    def dilate_iter(self, path_raw: List[np.ndarray], iter_num: int = 5,
                    res: float = 0.0, offset_x: float = 0.0):
        """
        Iterative decomposition with path simplification.

        Original: void dilate_iter(const vec_Vecf<Dim> &path_raw, int iter_num = 5,
                                    decimal_t res = 0, decimal_t offset_x = 0)
        """
        path = self._downsample(path_raw, res) if res > 0 else list(path_raw)
        self.dilate(path, offset_x)
        new_path = self._simplify(path)

        for i in range(iter_num):
            if len(new_path) == len(path):
                break
            path = new_path
            self.dilate(path, offset_x)
            new_path = self._simplify(path)

    @staticmethod
    def _downsample(ps: List[np.ndarray], d: float) -> List[np.ndarray]:
        """
        Uniformly sample path into segments of length d.

        Original: vec_Vecf<Dim> downsample(const vec_Vecf<Dim> &ps, decimal_t d)
        """
        if len(ps) < 2:
            return list(ps)

        path = []
        for i in range(1, len(ps)):
            dist = np.linalg.norm(ps[i] - ps[i - 1])
            cnt = max(1, int(np.ceil(dist / d)))
            for j in range(cnt):
                t = j / cnt
                path.append(ps[i - 1] + t * (ps[i] - ps[i - 1]))
        path.append(ps[-1])
        return path

    @staticmethod
    def _cal_closest_dist(pt: np.ndarray, vs: Polyhedron) -> float:
        """Get the minimum distance from a point to polyhedron faces."""
        dist = float('inf')
        for v in vs.hyperplanes():
            d = abs(np.dot(v.n_, pt - v.p_))
            if d < dist:
                dist = d
        return dist

    def _simplify(self, path: List[np.ndarray]) -> List[np.ndarray]:
        """
        Remove redundant waypoints: a point is redundant if it is inside the
        previous polyhedron and far enough from its boundaries.

        Original: vec_Vecf<Dim> simplify(const vec_Vecf<Dim>& path)
        """
        if len(path) <= 2:
            return list(path)

        ref_pt = path[0]
        new_path = [ref_pt]

        for i in range(2, len(path)):
            poly = self.polyhedrons_[i - 1]
            if poly.inside(ref_pt) and self._cal_closest_dist(ref_pt, poly) > 0.1:
                # Current ref_pt is still safely inside this polyhedron, skip
                pass
            else:
                ref_pt = path[i - 1]
                new_path.append(ref_pt)

        new_path.append(path[-1])
        return new_path


# Type aliases
IterativeDecomp2D = IterativeDecomp
IterativeDecomp3D = IterativeDecomp
