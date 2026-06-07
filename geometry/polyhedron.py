"""
Hyperplane, LinearConstraint, and Polyhedron classes.

Original: decomp_geometry/polyhedron.h
"""

import numpy as np
from typing import List, Tuple

from .data_types import epsilon


class Hyperplane:
    """
    Hyperplane defined by a point p_ and a normal n_.
    The half-space is: n_ · (x - p_) <= 0 (i.e., n_ points outward).

    Original: template<int Dim> struct Hyperplane
    """

    def __init__(self, p: np.ndarray = None, n: np.ndarray = None):
        self.p_ = p  # Point on the plane
        self.n_ = n  # Normal direction (points outside the free region)

    @property
    def dim(self) -> int:
        return len(self.p_) if self.p_ is not None else 0

    @property
    def point(self) -> np.ndarray:
        return self.p_

    @property
    def normal(self) -> np.ndarray:
        return self.n_

    def signed_dist(self, pt: np.ndarray) -> float:
        """
        Signed distance from point to hyperplane.
        Positive = outside (on normal side), negative = inside.

        Original: decimal_t signed_dist(const Vecf<Dim>& pt) const
        """
        return float(np.dot(self.n_, pt - self.p_))

    def dist(self, pt: np.ndarray) -> float:
        """Absolute distance from point to hyperplane."""
        return abs(self.signed_dist(pt))

    def __repr__(self):
        return f"Hyperplane(p={self.p_}, n={self.n_})"


# Type aliases
Hyperplane2D = Hyperplane
Hyperplane3D = Hyperplane


class LinearConstraint:
    """
    Linear constraint in the form A * x <= b.

    Original: template<int Dim> struct LinearConstraint
    """

    def __init__(self, A_or_p0=None, b_or_vs=None):
        """
        Can be constructed in two ways:
        1. LinearConstraint(A, b) -- directly from A and b matrices
        2. LinearConstraint(p0, vs) -- from interior point and list of hyperplanes

        Original: two constructors:
            LinearConstraint(const MatDNf<Dim>& A, const VecDf& b)
            LinearConstraint(const Vecf<Dim> p0, const vec_E<Hyperplane<Dim>>& vs)
        """
        if isinstance(A_or_p0, np.ndarray) and A_or_p0.ndim == 2:
            # Constructor 1: A, b
            self.A_ = A_or_p0
            self.b_ = b_or_vs
        elif isinstance(A_or_p0, np.ndarray) and A_or_p0.ndim == 1:
            # Constructor 2: interior point + hyperplanes
            p0 = A_or_p0
            vs = b_or_vs  # list of Hyperplane
            size = len(vs)

            if size == 0:
                self.A_ = np.empty((0, len(p0)))
                self.b_ = np.empty(0)
                return

            dim = len(p0)
            A = np.zeros((size, dim))
            b = np.zeros(size)

            for i, v in enumerate(vs):
                n = v.n_.copy()
                c = np.dot(v.p_, n)
                # Ensure n · p0 - c <= 0 (normal points outward)
                if np.dot(n, p0) - c > 0:
                    n = -n
                    c = -c
                A[i, :] = n
                b[i] = c

            self.A_ = A
            self.b_ = b
        else:
            self.A_ = None
            self.b_ = None

    @property
    def dim(self) -> int:
        return self.A_.shape[1] if self.A_ is not None else 0

    @property
    def num_constraints(self) -> int:
        return self.A_.shape[0] if self.A_ is not None else 0

    def inside(self, pt: np.ndarray) -> bool:
        """
        Check if point satisfies A * x <= b.

        Original: bool inside(const Vecf<Dim> &pt)
        """
        d = self.A_ @ pt - self.b_
        return np.all(d <= epsilon)

    def get_A(self) -> np.ndarray:
        return self.A_

    def get_b(self) -> np.ndarray:
        return self.b_

    def to_hpoly(self) -> np.ndarray:
        """
        Convert to H-representation matrix used by geo_utils.
        Returns (m, dim+1) matrix where each row is [h0, h1, ..., h_dim]
        representing h0*x + h1*y + ... + h_dim <= 0.
        """
        m = self.A_.shape[0]
        dim = self.A_.shape[1]
        hPoly = np.zeros((m, dim + 1))
        hPoly[:, :dim] = self.A_
        hPoly[:, dim] = -self.b_
        return hPoly

    def __repr__(self):
        return f"LinearConstraint(n_constraints={self.num_constraints}, dim={self.dim})"


# Type aliases
LinearConstraint2D = LinearConstraint
LinearConstraint3D = LinearConstraint


class Polyhedron:
    """
    Polyhedron defined by a set of hyperplanes.
    The interior is: {x | n_i · (x - p_i) <= 0 for all i}

    Original: template<int Dim> struct Polyhedron
    """

    def __init__(self, vs: List[Hyperplane] = None):
        self.vs_ = vs if vs is not None else []  # List of Hyperplane
        self.lc_ = None  # LinearConstraint (Ax <= b)
        self.vertices_ = None  # np.ndarray (3, n_vertices)

    @property
    def dim(self) -> int:
        if len(self.vs_) > 0:
            return self.vs_[0].dim
        return 0

    def add(self, v: Hyperplane):
        """Append a hyperplane to the polyhedron."""
        self.vs_.append(v)

    def inside(self, pt: np.ndarray) -> bool:
        """
        Check if point is inside the polyhedron.
        All half-space constraints must be satisfied.

        Original: bool inside(const Vecf<Dim>& pt) const
        """
        for v in self.vs_:
            if v.signed_dist(pt) > epsilon:
                return False
        return True

    def points_inside(self, O: List[np.ndarray]) -> List[np.ndarray]:
        """Filter points inside the polyhedron."""
        result = []
        for pt in O:
            if self.inside(pt):
                result.append(pt)
        return result

    def hyperplanes(self) -> List[Hyperplane]:
        """Get the hyperplane array."""
        return self.vs_

    def set_lc(self, lc: LinearConstraint):
        """Set the linear constraint representation."""
        self.lc_ = lc
        self.A_ = lc.A_
        self.b_ = lc.b_

    def set_vertices(self, vertices: np.ndarray):
        """Set the vertices of the polyhedron (3 x N matrix)."""
        self.vertices_ = vertices

    def get_linear_constraint(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get A and b for Ax <= b."""
        if self.lc_ is not None:
            return self.lc_.A_, self.lc_.b_
        # Build from hyperplanes
        dim = self.dim
        n = len(self.vs_)
        if n == 0:
            return np.empty((0, dim)), np.empty(0)
        A = np.zeros((n, dim))
        b = np.zeros(n)
        for i, v in enumerate(self.vs_):
            A[i, :] = v.n_
            b[i] = np.dot(v.n_, v.p_)
        return A, b

    def center(self) -> np.ndarray:
        """Compute the center (mean of vertices)."""
        if self.vertices_ is not None and self.vertices_.shape[1] > 0:
            return np.mean(self.vertices_, axis=1)
        return np.zeros(self.dim)

    def __repr__(self):
        return f"Polyhedron(dim={self.dim}, n_faces={len(self.vs_)})"


# Type aliases
Polyhedron2D = Polyhedron
Polyhedron3D = Polyhedron
