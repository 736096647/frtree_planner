"""
Geometric utility functions: rotations, convex hull, vertex enumeration.

Original: decomp_geometry/geometric_utils.h
"""

import numpy as np
from typing import List, Tuple
from scipy.spatial import ConvexHull

from .data_types import epsilon, IDENTITY_2D, IDENTITY_3D
from .polyhedron import Hyperplane, Polyhedron


def eigen_value(A: np.ndarray) -> np.ndarray:
    """
    Calculate eigenvalues of a symmetric matrix.

    Original: template<int Dim> Vecf<Dim> eigen_value(const Matf<Dim, Dim> &A)
    """
    return np.linalg.eigvalsh(A)


def vec2_to_rotation(v: np.ndarray) -> np.ndarray:
    """
    Calculate 2D rotation matrix from a vector (align the vector with x-axis).
    R * (v/|v|) = (1, 0)^T, meaning R rotates v to the x-axis.

    Original: inline Mat2f vec2_to_rotation(const Vec2f &v)
    """
    yaw = np.arctan2(v[1], v[0])
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def vec3_to_rotation(v: np.ndarray) -> np.ndarray:
    """
    Calculate 3D rotation matrix from a vector.
    Zero roll angle.

    Original: inline Mat3f vec3_to_rotation(const Vec3f &v)
    """
    rpy = np.array([
        0.0,  # roll = 0
        np.arctan2(-v[2], np.linalg.norm(v[:2])),  # pitch
        np.arctan2(v[1], v[0])  # yaw
    ])
    from scipy.spatial.transform import Rotation
    # RPY order: Z * Y * X
    return Rotation.from_euler('ZYX', rpy[[2, 1, 0]]).as_matrix()


def sort_pts(pts: List[np.ndarray]) -> List[np.ndarray]:
    """
    Sort planar points in counter-clockwise order around their centroid.

    Original: inline vec_Vec2f sort_pts(const vec_Vec2f &pts)
    """
    if len(pts) == 0:
        return pts

    avg = np.mean(np.asarray(pts), axis=0)
    # Sort by angle around centroid
    indexed = [(np.arctan2(pt[1] - avg[1], pt[0] - avg[0]), pt) for pt in pts]
    indexed.sort(key=lambda x: x[0])
    return [p for _, p in indexed]


def line_intersect(v1: Tuple[np.ndarray, np.ndarray],
                   v2: Tuple[np.ndarray, np.ndarray]) -> Tuple[bool, np.ndarray]:
    """
    Find intersection between two lines on the same plane.
    v1 = (direction, point_on_line)
    v2 = (direction, point_on_line)

    Returns (success, intersection_point)

    Original: inline bool line_intersect(const std::pair<Vec2f, Vec2f> &v1,
                                          const std::pair<Vec2f, Vec2f> &v2, Vec2f &pi)
    """
    dir1, pt1 = v1
    dir2, pt2 = v2

    # Line 1: a1*x + b1*y = c1 (normal = (-v.y, v.x))
    a1 = -dir1[1]
    b1 = dir1[0]
    c1 = a1 * pt1[0] + b1 * pt1[1]

    # Line 2: a2*x + b2*y = c2
    a2 = -dir2[1]
    b2 = dir2[0]
    c2 = a2 * pt2[0] + b2 * pt2[1]

    det = a1 * b2 - a2 * b1
    if abs(det) < epsilon:
        return False, np.zeros(2)

    x = (c1 * b2 - c2 * b1) / det
    y = (c1 * a2 - c2 * a1) / (a2 * b1 - a1 * b2)

    if np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y):
        return False, np.zeros(2)

    return True, np.array([x, y])


def line_intersects(lines: List[Tuple[np.ndarray, np.ndarray]]) -> List[np.ndarray]:
    """
    Find all pairwise intersections between multiple lines.

    Original: inline vec_Vec2f line_intersects(const vec_E<std::pair<Vec2f, Vec2f>> &lines)
    """
    pts = []
    n = len(lines)
    for i in range(n):
        for j in range(i + 1, n):
            ok, pi = line_intersect(lines[i], lines[j])
            if ok:
                pts.append(pi)
    return pts


def cal_vertices_2d(poly: Polyhedron) -> List[np.ndarray]:
    """
    Find extreme points (vertices) of a 2D polyhedron.

    Original: inline vec_Vec2f cal_vertices(const Polyhedron2D &poly)
    """
    vs = poly.hyperplanes()
    if len(vs) < 3:
        return []

    # Each hyperplane defines a line: n · x = n · p
    # We need intersection of each pair of lines
    lines = []
    for v in vs:
        n = v.n_
        # Direction along the hyperplane boundary
        direction = np.array([-n[1], n[0]])
        direction = direction / np.linalg.norm(direction)
        lines.append((direction, v.p_))

    vts = line_intersects(lines)
    # Filter: keep only points that are inside the polyhedron
    vts_inside = poly.points_inside(vts)
    vts_inside = sort_pts(vts_inside)

    return vts_inside


def cal_vertices_3d(poly: Polyhedron) -> List[List[np.ndarray]]:
    """
    Find the vertices of a 3D polyhedron, grouped by face.

    Original: inline vec_E<vec_Vec3f> cal_vertices(const Polyhedron3D &poly)
    """
    from scipy.spatial import ConvexHull

    vts = poly.hyperplanes()
    bds = []

    for i, vi in enumerate(vts):
        t = vi.p_  # point on face
        n = vi.n_  # normal of face

        # Rotation from world to face-local frame (z-axis aligned with normal)
        # Use scipy for robust rotation
        from scipy.spatial.transform import Rotation
        z_axis = np.array([0, 0, 1.0])
        cross = np.cross(z_axis, n)
        cross_norm = np.linalg.norm(cross)
        if cross_norm < epsilon:
            # Normal is aligned with z-axis
            if n[2] > 0:
                R = IDENTITY_3D
            else:
                R = Rotation.from_euler('X', np.pi).as_matrix()
        else:
            angle = np.arccos(np.clip(np.dot(z_axis, n), -1, 1))
            axis = cross / cross_norm
            R = Rotation.from_rotvec(angle * axis).as_matrix()

        # Find lines (intersections of face plane with other hyperplane planes)
        lines = []
        for j, vj in enumerate(vts):
            if j == i:
                continue
            nw = vj.n_
            nb = R.T @ nw  # in face-local frame
            bb = np.dot(vj.p_, nw) - np.dot(nw, t)

            # Line direction in local frame (2D)
            v2d = np.array([-nb[1], nb[0]])  # cross(z, nb) in 2D
            v2d_norm = np.linalg.norm(v2d)
            if v2d_norm < epsilon:
                continue
            v2d = v2d / v2d_norm

            # Point on the line in local frame (2D)
            if abs(nb[1]) > epsilon:
                p2d = np.array([0.0, bb / nb[1]])
            elif abs(nb[0]) > epsilon:
                p2d = np.array([bb / nb[0], 0.0])
            else:
                continue

            lines.append((v2d, p2d))

        # Find all intersection points
        pts = line_intersects(lines)

        # Filter points inside the polyhedron
        pts_inside = []
        for pt_2d in pts:
            # Convert to world frame
            p_world = R @ np.array([pt_2d[0], pt_2d[1], 0.0]) + t
            if poly.inside(p_world):
                pts_inside.append(pt_2d)

        if len(pts_inside) >= 3:
            # Sort in plane frame
            pts_inside = sort_pts(pts_inside)
            # Convert to world frame
            points_valid = [R @ np.array([p[0], p[1], 0.0]) + t for p in pts_inside]
            bds.append(points_valid)

    return bds


def cal_vertices(poly: Polyhedron) -> np.ndarray:
    """
    Unified function to enumerate vertices from H-representation of a 3D polyhedron.
    Uses scipy.spatial.ConvexHull for robust computation.

    Returns (3, n_vertices) numpy array.
    """
    if poly.lc_ is not None:
        from ..utils.sd_geometry import enumerate_vertices
        hPoly = poly.lc_.to_hpoly()
        vPoly = enumerate_vertices(hPoly)
        return vPoly
    else:
        # Build H-rep from hyperplanes
        dim = poly.dim
        n = len(poly.vs_)
        if n == 0:
            return np.empty((3, 0))
        hPoly = np.zeros((n, dim + 1))
        for i, v in enumerate(poly.vs_):
            hPoly[i, :dim] = v.n_
            hPoly[i, dim] = -np.dot(v.n_, v.p_)
        from ..utils.sd_geometry import enumerate_vertices
        return enumerate_vertices(hPoly)


def cal_convex_hull(pts: List[np.ndarray]) -> List[np.ndarray]:
    """
    Calculate the convex hull of 2D points using the wrapping (Jarvis march) method.

    Original: inline vec_Vec2f cal_convex_hull(const vec_Vec2f &pts)
    """
    if len(pts) < 3:
        return list(pts)

    pts_arr = np.asarray(pts)

    # Find leftmost point
    p0 = pts_arr[0]
    for pt in pts_arr:
        if pt[0] < p0[0] or (pt[0] == p0[0] and pt[1] < p0[1]):
            p0 = pt

    vs = [p0]
    while True:
        ref_pt = vs[-1]
        # Find next hull point
        end_pt = p0 if len(vs) == 1 else None

        for pt in pts_arr:
            if np.array_equal(pt, ref_pt):
                continue
            dir_vec = pt - ref_pt
            dir_norm = np.linalg.norm(dir_vec)
            if dir_norm < epsilon:
                continue
            dir_vec = dir_vec / dir_norm
            hp = Hyperplane(ref_pt, np.array([-dir_vec[1], dir_vec[0]]))
            most_left = True
            for q in pts_arr:
                if np.array_equal(q, pt) or np.array_equal(q, ref_pt):
                    continue
                if hp.signed_dist(q) > 0:
                    most_left = False
                    break
            if most_left:
                end_pt = pt
                break

        if end_pt is None or np.array_equal(end_pt, p0):
            break
        vs.append(end_pt)

    return vs


def get_convex_hull(pts: List[np.ndarray]) -> Polyhedron:
    """
    Get a Polyhedron2D from the convex hull of points.

    Original: inline Polyhedron2D get_convex_hull(const vec_Vec2f &pts)
    """
    poly = Polyhedron()
    if len(pts) < 3:
        return poly

    prev_dir = np.array([-1.0, -1.0])
    for i in range(len(pts) - 1):
        j = i + 1
        dir_vec = pts[j] - pts[i]
        dir_vec = dir_vec / np.linalg.norm(dir_vec)
        if not np.array_equal(dir_vec, prev_dir):
            mid = (pts[i] + pts[j]) / 2
            normal = np.array([-dir_vec[1], dir_vec[0]])
            poly.add(Hyperplane(mid, normal))
            prev_dir = dir_vec

    # Close the hull
    j = len(pts) - 1
    dir_vec = pts[0] - pts[j]
    if np.linalg.norm(dir_vec) > epsilon:
        dir_vec = dir_vec / np.linalg.norm(dir_vec)
        mid = (pts[j] + pts[0]) / 2
        normal = np.array([-dir_vec[1], dir_vec[0]])
        poly.add(Hyperplane(mid, normal))

    return poly


def minkowski_sum(A: Polyhedron, B: Polyhedron, Bc: np.ndarray) -> Polyhedron:
    """
    Minkowski sum: add B to A with center Bc.

    Original: inline Polyhedron2D minkowski_sum(const Polyhedron2D &A,
                  const Polyhedron2D &B, const Vec2f &Bc)
    """
    A_vertices = cal_vertices_2d(A)
    B_vertices = cal_vertices_2d(B)

    C_vertices = []
    for a in A_vertices:
        for b in B_vertices:
            C_vertices.append(a + b - Bc)

    return get_convex_hull(cal_convex_hull(C_vertices))
