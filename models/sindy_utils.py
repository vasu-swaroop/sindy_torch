import numpy as np
from scipy.special import binom
from scipy.integrate import odeint


def library_size(n, poly_order, use_sine=False, include_constant=True):
    l = 0
    for k in range(poly_order + 1):
        l += int(binom(n + k - 1, k))
    if use_sine:
        l += n
    if not include_constant:
        l -= 1
    return l


def sindy_library(X: np.ndarray, poly_order: int, include_sine: bool = False, include_constant: bool = True) -> np.ndarray:
    """Build SINDy feature library for data X (shape m x n).

    Returns a matrix (m x l) of features including constant, polynomials up to poly_order,
    and optional sine terms.
    """
    m, n = X.shape
    l = library_size(n, poly_order, include_sine, include_constant)
    library = np.ones((m, l))
    index = 1 if include_constant else 0

    # linear terms
    for i in range(n):
        library[:, index] = X[:, i]
        index += 1

    # higher order monomials
    if poly_order > 1:
        for degree in range(2, poly_order + 1):
            # combinations with replacement of length=degree
            # generate indices in non-decreasing order
            from itertools import combinations_with_replacement

            for combo in combinations_with_replacement(range(n), degree):
                term = np.ones(m)
                for idx in combo:
                    term = term * X[:, idx]
                library[:, index] = term
                index += 1

    if include_sine:
        for i in range(n):
            library[:, index] = np.sin(X[:, i])
            index += 1

    return library


def sindy_library_order2(X: np.ndarray, dX: np.ndarray, poly_order: int, include_sine: bool = False) -> np.ndarray:
    """Build SINDy library for concatenated [X, dX] (useful for second-order models).
    """
    m, n = X.shape
    l = library_size(2 * n, poly_order, include_sine, True)
    library = np.ones((m, l))
    index = 1

    X_combined = np.concatenate((X, dX), axis=1)

    for i in range(2 * n):
        library[:, index] = X_combined[:, i]
        index += 1

    if poly_order > 1:
        for degree in range(2, poly_order + 1):
            from itertools import combinations_with_replacement

            for combo in combinations_with_replacement(range(2 * n), degree):
                term = np.ones(m)
                for idx in combo:
                    term = term * X_combined[:, idx]
                library[:, index] = term
                index += 1

    if include_sine:
        for i in range(2 * n):
            library[:, index] = np.sin(X_combined[:, i])
            index += 1

    return library


def sindy_fit(RHS: np.ndarray, LHS: np.ndarray, coefficient_threshold: float) -> np.ndarray:
    """Perform iterative thresholded least squares (numpy version).

    RHS: feature/library matrix (m x p)
    LHS: targets (m x n)
    Returns Xi (p x n) coefficients.
    """
    Xi = np.linalg.lstsq(RHS, LHS, rcond=None)[0]

    for k in range(10):
        small_inds = (np.abs(Xi) < coefficient_threshold)
        Xi[small_inds] = 0
        for i in range(LHS.shape[1]):
            big_inds = ~small_inds[:, i]
            if np.where(big_inds)[0].size == 0:
                continue
            Xi[big_inds, i] = np.linalg.lstsq(RHS[:, big_inds], LHS[:, i], rcond=None)[0]
    return Xi


def sindy_simulate(x0: np.ndarray, t: np.ndarray, Xi: np.ndarray, poly_order: int, include_sine: bool):
    """Simulate SINDy model given coefficients Xi. x0 is initial state (n,), t is time array."""
    n = x0.size

    def f(x, _t):
        phi = sindy_library(np.array(x).reshape((1, n)), poly_order, include_sine)
        return (phi @ Xi).reshape((n,))

    x = odeint(f, x0, t)
    return x


def sindy_simulate_order2(x0: np.ndarray, dx0: np.ndarray, t: np.ndarray, Xi: np.ndarray, poly_order: int, include_sine: bool):
    """Simulate second-order SINDy by transforming coefficients to first-order form then using sindy_simulate."""
    n = 2 * x0.size
    l = Xi.shape[0]

    Xi_order1 = np.zeros((l, n))
    for i in range(n // 2):
        Xi_order1[2 * (i + 1), i] = 1.0
        Xi_order1[:, i + n // 2] = Xi[:, i]

    return sindy_simulate(np.concatenate((x0, dx0)), t, Xi_order1, poly_order, include_sine)
