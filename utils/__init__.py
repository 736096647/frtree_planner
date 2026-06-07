"""
Geometry utilities wrapping scipy for QuickHull and SDLP functionality.

Original C++ files:
- third_party/geo_utils/geo_utils.hpp
- third_party/geo_utils/quickhull.hpp
- third_party/geo_utils/sdlp.hpp
"""

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.optimize import linprog


def find_interior(hPoly: np.ndarray) -> np.ndarray:
    """
    Find an interior point of an H-representation polytope.

    Solves: max_{x, t} t
            s.t.  A_i·x + t <= -h_i   for all i

    where each row of hPoly is [h0, h1, ..., h_dim, h_last] representing
    h0*x0 + h1*x1 + ... + h_dim-1*x_dim-1 + h_last <= 0.

    The dimension is inferred from hPoly: (m, dim+1).

    Original: inline bool findInterior(const Eigen::MatrixX4d &hPoly, Eigen::Vector3d &interior)

    Returns interior point or raises ValueError.
    """
    m = hPoly.shape[0]  # number of constraints
    dim = hPoly.shape[1] - 1  # spatial dimension

    if m == 0:
        return np.zeros(dim)

    # Normalize constraint rows
    hNorm = np.linalg.norm(hPoly[:, :dim], axis=1, keepdims=True)
    hNorm = np.maximum(hNorm, 1e-10)

    A = hPoly[:, :dim] / hNorm  # (m, dim)
    h_column = hPoly[:, dim:dim+1] / hNorm  # (m, 1)

    # Build LP: c has dim zeros + -1 for t
    c = np.zeros(dim + 1)
    c[-1] = -1.0

    A_ub = np.hstack([A, np.ones((m, 1))])
    b_ub = -h_column.flatten()

    # Bounds: x_i free for all dim, t free
    bounds = [(None, None)] * (dim + 1)

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if not result.success or result.fun >= 0.0 or np.isinf(result.fun):
        raise ValueError("Failed to find interior point")

    return result.x[:dim]


def enumerate_vertices(hPoly: np.ndarray, epsilon: float = 1.0e-6) -> np.ndarray:
    """
    Enumerate vertices from H-representation of a 3D convex polyhedron.

    Each row of hPoly is [h0, h1, h2, h3] representing:
        h0*x + h1*y + h2*z + h3 <= 0

    Returns (3, n_vertices) numpy array.

    Original: inline void enumerateVs(const Eigen::MatrixX4d &hPoly,
                                       const Eigen::Vector3d &inner,
                                       Eigen::Matrix3Xd &vPoly,
                                       const double epsilon = 1.0e-6)
    """
    dim = hPoly.shape[1] - 1

    try:
        # Try using scipy's HalfspaceIntersection (works for any dimension)
        interior = find_interior(hPoly)

        try:
            hs = HalfspaceIntersection(hPoly, interior)
            vertices = hs.intersections.T  # (dim, n_vertices)
            return vertices
        except Exception:
            pass

        # Fallback: quickhull-like dual approach from geo_utils.hpp
        b = -hPoly[:, dim] - hPoly[:, :dim] @ interior
        b = np.maximum(np.abs(b), 1e-10)

        A = (hPoly[:, :dim].T / b).T  # (m, dim)

        if dim == 3:
            try:
                hull = ConvexHull(A)
                n_faces = len(hull.simplices)
                rV = np.zeros((3, n_faces))

                for i, simplex in enumerate(hull.simplices):
                    p0 = A[simplex[0]]
                    p1 = A[simplex[1]]
                    p2 = A[simplex[2]]
                    edge0 = p1 - p0
                    edge1 = p2 - p1
                    normal = np.cross(edge0, edge1)
                    dot_val = np.dot(normal, p0)
                    if abs(dot_val) < 1e-10:
                        rV[:, i] = 0
                    else:
                        rV[:, i] = normal / dot_val

                rV_filtered = _filter_vertices(rV, epsilon)
                vPoly = rV_filtered + interior.reshape(dim, 1)
                return vPoly
            except Exception:
                return _enumerate_vertices_lp(hPoly)

        elif dim == 2:
            # For 2D, use simpler approach: each pair of constraints gives a vertex
            return _enumerate_vertices_lp_2d(hPoly)

        else:
            return _enumerate_vertices_lp(hPoly)

    except Exception as e:
        raise ValueError(f"Failed to enumerate vertices: {e}")


def _filter_vertices(rV: np.ndarray, epsilon: float) -> np.ndarray:
    """Filter duplicate vertices. Original: filterVs()"""
    if rV.shape[1] == 0:
        return rV

    mag = max(abs(rV.max()), abs(rV.min()))
    res = mag * max(abs(epsilon) / mag, 1e-15)
    if res < 1e-15:
        res = 1e-15

    quantized = (rV / res).round()
    # Remove duplicates
    seen = set()
    keep = []
    for i in range(rV.shape[1]):
        key = tuple(quantized[:, i].astype(int))
        if key not in seen:
            seen.add(key)
            keep.append(i)

    return rV[:, keep]


def _enumerate_vertices_lp_2d(hPoly: np.ndarray) -> np.ndarray:
    """
    Enumerate vertices of a 2D polygon from its H-representation.
    Uses line intersection for each pair of constraints.
    """
    m = hPoly.shape[0]
    vertices = []

    for i in range(m):
        for j in range(i + 1, m):
            # Intersection of two lines: a_i*x + b_i*y + c_i = 0 and a_j*x + b_j*y + c_j = 0
            A = hPoly[[i, j], :2]  # [a_i, b_i; a_j, b_j]
            b = -hPoly[[i, j], 2]   # [-c_i; -c_j]

            try:
                x = np.linalg.solve(A, b)
                # Check if x satisfies all constraints
                if np.all(hPoly[:, :2] @ x + hPoly[:, 2] <= 1e-6):
                    vertices.append(x)
            except np.linalg.LinAlgError:
                continue

    if len(vertices) == 0:
        return np.empty((2, 0))

    # Sort vertices CCW
    verts = np.column_stack(vertices)
    center = np.mean(verts, axis=1)
    angles = np.arctan2(verts[1, :] - center[1], verts[0, :] - center[0])
    idx = np.argsort(angles)
    return verts[:, idx]


def _enumerate_vertices_lp(hPoly: np.ndarray) -> np.ndarray:
    """
    Enumerate vertices using linear programming for each pair of constraints.
    This is a slow fallback method.
    """
    m = hPoly.shape[0]
    vertices = []

    # For each triple of constraints, try to find intersection
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                # Solve: the intersection of 3 planes
                A = hPoly[[i, j, k], :3]
                b = -hPoly[[i, j, k], 3]

                try:
                    x = np.linalg.solve(A, b)
                    # Check if x satisfies all constraints
                    if np.all(hPoly[:, :3] @ x + hPoly[:, 3] <= 1e-6):
                        vertices.append(x)
                except np.linalg.LinAlgError:
                    continue

    if len(vertices) == 0:
        return np.empty((3, 0))

    return np.column_stack(vertices)


def check_overlap(hPoly0: np.ndarray, hPoly1: np.ndarray,
                  eps: float = 1.0e-6) -> bool:
    """
    Check if two convex polytopes overlap (intersect).

    Original: inline bool overlap(const Eigen::MatrixX4d &hPoly0,
                                   const Eigen::MatrixX4d &hPoly1,
                                   const double eps = 1.0e-6)
    """
    m = hPoly0.shape[0]
    n = hPoly1.shape[0]
    dim = hPoly0.shape[1] - 1

    # Combine constraints: [A0, 1] · [x, t] <= -c0, [A1, 1] · [x, t] <= -c1
    A_ub = np.vstack([
        np.hstack([hPoly0[:, :dim], np.ones((m, 1))]),
        np.hstack([hPoly1[:, :dim], np.ones((n, 1))])
    ])
    b_ub = np.hstack([-hPoly0[:, dim], -hPoly1[:, dim]])

    c = np.zeros(dim + 1)
    c[-1] = -1.0

    bounds = [(None, None)] * (dim + 1)

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if not result.success:
        return False

    return result.fun < -eps and not np.isinf(result.fun)
