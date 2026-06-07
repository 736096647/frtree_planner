"""
Type aliases for geometric computations, replacing Eigen types from the C++ code.

Original: decomp_basis/data_type.h
"""

import numpy as np
from typing import List

# Numerical tolerance (original: epsilon_ = 1e-10)
epsilon = 1e-10

# Floating point precision (original: typedef double decimal_t)
# We use float64 (double) throughout.

# --- Vector types ---
# Eigen 1D float vector of size N (original: Vecf<N>)
Vec2f = np.ndarray  # shape (2,)
Vec3f = np.ndarray  # shape (3,)
Vec4f = np.ndarray  # shape (4,)
Vec6f = np.ndarray  # shape (6,)
VecDf = np.ndarray  # shape (n,)

# --- Matrix types ---
# MxN Eigen matrix (original: Matf<M, N>)
Mat2f = np.ndarray  # shape (2,2)
Mat3f = np.ndarray  # shape (3,3)
Mat4f = np.ndarray  # shape (4,4)
Mat6f = np.ndarray  # shape (6,6)
MatDf = np.ndarray  # shape (m,n)
MatD2f = np.ndarray  # shape (n,2)
MatD3f = np.ndarray  # shape (n,3)

# --- Common type constructors ---

def make_vec2f(x=0.0, y=0.0) -> np.ndarray:
    """Create a 2D float vector."""
    return np.array([x, y], dtype=np.float64)


def make_vec3f(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    """Create a 3D float vector."""
    return np.array([x, y, z], dtype=np.float64)


def make_vec6f(vals=None) -> np.ndarray:
    """Create a 6D float vector."""
    if vals is not None:
        return np.array(vals, dtype=np.float64)
    return np.zeros(6, dtype=np.float64)


def make_mat2f(data=None) -> np.ndarray:
    """Create a 2x2 float matrix."""
    if data is not None:
        return np.array(data, dtype=np.float64).reshape(2, 2)
    return np.zeros((2, 2), dtype=np.float64)


def make_mat3f(data=None) -> np.ndarray:
    """Create a 3x3 float matrix."""
    if data is not None:
        return np.array(data, dtype=np.float64).reshape(3, 3)
    return np.zeros((3, 3), dtype=np.float64)


# Common constants
UNIT_X_2D = make_vec2f(1.0, 0.0)
UNIT_Y_2D = make_vec2f(0.0, 1.0)
UNIT_X_3D = make_vec3f(1.0, 0.0, 0.0)
UNIT_Y_3D = make_vec3f(0.0, 1.0, 0.0)
UNIT_Z_3D = make_vec3f(0.0, 0.0, 1.0)
ZERO_2D = make_vec2f(0.0, 0.0)
ZERO_3D = make_vec3f(0.0, 0.0, 0.0)
IDENTITY_2D = np.eye(2, dtype=np.float64)
IDENTITY_3D = np.eye(3, dtype=np.float64)
