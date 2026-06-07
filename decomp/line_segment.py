"""
LineSegment decomposition: dilate a line segment into an ellipsoid and polyhedron.

Original: decomp_util/line_segment.h
"""

import numpy as np
from typing import List

from .decomp_base import DecompBase
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polyhedron import Hyperplane, Polyhedron
from ..geometry.geometric_utils import vec2_to_rotation, vec3_to_rotation
from ..geometry.data_types import epsilon


class LineSegment(DecompBase):
    """
    Dilate a line segment p1→p2 into a maximal-volume ellipsoid,
    then find the polyhedron that separates it from obstacles.

    Original: template<int Dim> class LineSegment : public DecompBase<Dim>
    """

    def __init__(self, p1: np.ndarray = None, p2: np.ndarray = None):
        """
        Args:
            p1: Start of line segment (Dim,)
            p2: End of line segment (Dim,)
        """
        if p1 is not None:
            dim = len(p1)
            super().__init__(dim)
            self.p1_ = p1.copy()
            self.p2_ = p2.copy()
        else:
            super().__init__(0)
            self.p1_ = None
            self.p2_ = None

    def get_line_segment(self) -> List[np.ndarray]:
        return [self.p1_, self.p2_]

    def dilate(self, offset_x: float = 0.0):
        """
        Inflate the line segment.
        1. Find maximal ellipsoid along the segment
        2. Find enclosing polyhedron from obstacles
        3. Add local bounding box

        Original: void dilate(decimal_t radius)
        """
        self._find_ellipsoid(offset_x)
        self._find_polyhedron()
        self._add_local_bbox(self.polyhedron_)

    def _add_local_bbox(self, Vs: Polyhedron):
        """
        Add local bounding box hyperplanes.
        The bbox is defined in a frame aligned with the line segment direction.

        Original: void add_local_bbox(Polyhedron<Dim> &Vs)
        """
        if np.linalg.norm(self.local_bbox_) == 0:
            return

        dim = self.dim
        dir_vec = self.p2_ - self.p1_
        dir_norm = np.linalg.norm(dir_vec)
        if dir_norm < epsilon:
            dir_vec = np.zeros(dim)
            dir_vec[0] = 1.0
        else:
            dir_vec = dir_vec / dir_norm

        # Horizontal direction (perpendicular to dir in xy-plane)
        if dim == 2:
            dir_h = np.array([dir_vec[1], -dir_vec[0]])
            if np.linalg.norm(dir_h) == 0:
                dir_h = np.array([-1.0, 0.0])
        else:  # dim == 3
            dir_h = np.array([dir_vec[1], -dir_vec[0], 0.0])
            if np.linalg.norm(dir_h) < epsilon:
                dir_h = np.array([-1.0, 0.0, 0.0])

        dir_h = dir_h / np.linalg.norm(dir_h)

        # Along horizontal (y in local frame)
        pp1 = self.p1_ + dir_h * self.local_bbox_[1]
        pp2 = self.p1_ - dir_h * self.local_bbox_[1]
        Vs.add(Hyperplane(pp1, dir_h))
        Vs.add(Hyperplane(pp2, -dir_h))

        # Along segment direction (x in local frame)
        pp3 = self.p2_ + dir_vec * self.local_bbox_[0]
        pp4 = self.p1_ - dir_vec * self.local_bbox_[0]
        Vs.add(Hyperplane(pp3, dir_vec))
        Vs.add(Hyperplane(pp4, -dir_vec))

        # Along z (vertical) for 3D
        if dim > 2:
            # dir_v = dir × dir_h (cross product)
            dir_v = np.array([
                dir_vec[1] * dir_h[2] - dir_vec[2] * dir_h[1],
                dir_vec[2] * dir_h[0] - dir_vec[0] * dir_h[2],
                dir_vec[0] * dir_h[1] - dir_vec[1] * dir_h[0]
            ])
            if np.linalg.norm(dir_v) < epsilon:
                dir_v = np.array([0.0, 0.0, 1.0])
            dir_v = dir_v / np.linalg.norm(dir_v)

            pp5 = self.p1_ + dir_v * self.local_bbox_[2]
            pp6 = self.p1_ - dir_v * self.local_bbox_[2]
            Vs.add(Hyperplane(pp5, dir_v))
            Vs.add(Hyperplane(pp6, -dir_v))

    def _make_local_bbox_polyhedron(self) -> Polyhedron:
        """Create polyhedron from local_bbox for filtering."""
        Vs = Polyhedron()
        if np.linalg.norm(self.local_bbox_) > 0:
            self._add_local_bbox(Vs)
        return Vs

    def _find_ellipsoid(self, offset_x: float):
        """
        Find the maximal ellipsoid along the line segment.
        Dispatches to 2D or 3D implementation.

        Original: find_ellipsoid (SFINAE for Dim==2 and Dim==3)
        """
        if self.dim == 2:
            self._find_ellipsoid_2d(offset_x)
        elif self.dim == 3:
            self._find_ellipsoid_3d(offset_x)
        else:
            raise ValueError(f"Unsupported dimension: {self.dim}")

    def _find_ellipsoid_2d(self, offset_x: float):
        """
        Find ellipsoid in 2D.

        Original: template<int U = Dim> find_ellipsoid(double offset_x) (SFINAE U==2)
        """
        f = np.linalg.norm(self.p1_ - self.p2_) / 2.0
        C = f * np.eye(2, dtype=np.float64)
        axes = np.full(2, f, dtype=np.float64)
        C[0, 0] += offset_x
        axes[0] += offset_x

        if axes[0] > 0:
            ratio = axes[1] / axes[0]
            axes *= ratio
            C *= ratio

        # Rotation from world to segment-aligned frame
        Ri = vec2_to_rotation(self.p2_ - self.p1_)
        C = Ri @ C @ Ri.T

        E = Ellipsoid(C, (self.p1_ + self.p2_) / 2.0)

        # Find obstacles inside the ellipsoid
        obs = E.points_inside(self.obs_)
        obs_inside = obs

        # Iteratively shrink short axis (with max iterations to prevent hangs)
        max_iters = 200
        for _iter in range(max_iters):
            if len(obs_inside) == 0:
                break
            pw = E.closest_point(obs_inside)
            # Transform to ellipsoid frame
            p_local = Ri.T @ (pw - E.d_)

            if abs(p_local[0]) < axes[0]:
                denom = np.sqrt(max(1 - (p_local[0] / axes[0]) ** 2, epsilon))
                new_axis = abs(p_local[1]) / denom
                if new_axis < axes[1]:
                    axes[1] = new_axis

            new_C = np.eye(2)
            new_C[0, 0] = axes[0]
            new_C[1, 1] = axes[1]
            E.C_ = Ri @ new_C @ Ri.T

            # Remove obstacles now outside
            obs_new = []
            for pt in obs_inside:
                if 1.0 - E.dist(pt) > epsilon:
                    obs_new.append(pt)

            # Safety: if no points removed, force removal of closest point
            if len(obs_new) == len(obs_inside):
                obs_new = [pt for pt in obs_inside
                           if not np.allclose(pt, pw, atol=1e-8)]
            obs_inside = obs_new

        self.ellipsoid_ = E

    def _find_ellipsoid_3d(self, offset_x: float):
        """
        Find ellipsoid in 3D.

        Original: template<int U = Dim> find_ellipsoid(double offset_x) (SFINAE U==3)
        """
        from scipy.spatial.transform import Rotation

        f = np.linalg.norm(self.p1_ - self.p2_) / 2.0
        C = f * np.eye(3, dtype=np.float64)
        axes = np.full(3, f, dtype=np.float64)
        C[0, 0] += offset_x
        axes[0] += offset_x

        if axes[0] > 0:
            ratio = axes[1] / axes[0]
            axes *= ratio
            C *= ratio

        # Initial rotation (roll = 0)
        Ri = vec3_to_rotation(self.p2_ - self.p1_)
        C = Ri @ C @ Ri.T

        E = Ellipsoid(C, (self.p1_ + self.p2_) / 2.0)
        Rf = Ri

        obs = E.points_inside(self.obs_)

        # Phase 1: adjust axes[1] (shorter axes in yz-plane)
        obs_inside = obs
        for _iter1 in range(200):
            if len(obs_inside) == 0:
                break
            pw = E.closest_point(obs_inside)
            p_local = Ri.T @ (pw - E.d_)

            roll = np.arctan2(p_local[2], p_local[1])
            # Build quaternion: rotation around x-axis by roll
            Rf = Ri @ Rotation.from_euler('X', roll).as_matrix()
            p_local = Rf.T @ (pw - E.d_)

            if abs(p_local[0]) < axes[0]:
                denom = np.sqrt(max(1 - (p_local[0] / axes[0]) ** 2, epsilon))
                new_axis = abs(p_local[1]) / denom
                if new_axis < axes[1]:
                    axes[1] = new_axis

            new_C = np.eye(3)
            new_C[0, 0] = axes[0]
            new_C[1, 1] = axes[1]
            new_C[2, 2] = axes[1]
            E.C_ = Rf @ new_C @ Rf.T

            obs_new = []
            for pt in obs_inside:
                if 1.0 - E.dist(pt) > epsilon:
                    obs_new.append(pt)
            if len(obs_new) == len(obs_inside):
                obs_new = [pt for pt in obs_inside
                           if not np.allclose(pt, pw, atol=1e-8)]
            obs_inside = obs_new

        # Reset with axes[2] and Phase 2: adjust axes[2] (vertical)
        new_C = np.eye(3)
        new_C[0, 0] = axes[0]
        new_C[1, 1] = axes[1]
        new_C[2, 2] = axes[2]  # original vertical axis
        E.C_ = Rf @ new_C @ Rf.T
        obs_inside = E.points_inside(obs)

        for _iter2 in range(200):
            if len(obs_inside) == 0:
                break
            pw = E.closest_point(obs_inside)
            p_local = Rf.T @ (pw - E.d_)

            dd = 1.0 - (p_local[0] / axes[0]) ** 2 - (p_local[1] / axes[1]) ** 2
            if dd > epsilon:
                new_axis = abs(p_local[2]) / np.sqrt(dd)
                if new_axis < axes[2]:
                    axes[2] = new_axis

            new_C = np.eye(3)
            new_C[0, 0] = axes[0]
            new_C[1, 1] = axes[1]
            new_C[2, 2] = axes[2]
            E.C_ = Rf @ new_C @ Rf.T

            obs_new = []
            for pt in obs_inside:
                if 1.0 - E.dist(pt) > epsilon:
                    obs_new.append(pt)
            if len(obs_new) == len(obs_inside):
                obs_new = [pt for pt in obs_inside
                           if not np.allclose(pt, pw, atol=1e-8)]
            obs_inside = obs_new

        self.ellipsoid_ = E


# Type aliases
LineSegment2D = LineSegment  # For dim=2
LineSegment3D = LineSegment  # For dim=3
