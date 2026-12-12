import numbers

import numpy as np


def check_num_classes(J):
    """Validate the number of classes and return it as a Python ``int``.

    Parameters
    ----------
    J : int
        Number of classes. Integer types of NumPy are accepted, ``bool`` is not.

    Raises
    ------
    ValueError
        If ``J`` is not an integer greater than 1.
    """
    if isinstance(J, bool) or not isinstance(J, numbers.Integral) or J < 2:
        raise ValueError(f"{J=} must be a positive integer greater than 1")
    return int(J)


def get_intervals(n):
    """Get n evenly-spaced intervals in :math:`[0,1]`.

    Parameters
    ----------
    n : int
        Number of intervals.

    Returns
    -------
    intervals: list
        List of intervals.
    """

    points = np.linspace(1e-9, 1 - 1e-9, n + 1)
    intervals = []
    for i in range(0, points.size - 1):
        intervals.append((points[i], points[i + 1]))

    return intervals


def triangular_cdf(x: float, a: float, b: float, c: float):
    """
    Triangular distribution CDF.

    Parameters
    ----------
    x : float
        Value.
    a : float
        Lower bound.
    b : float
        Upper bound.
    c : float
        Mode.
    """
    if x <= a:
        return 0
    elif a < x < c:
        return pow(x - a, 2) / ((b - a) * (c - a))
    elif c < x < b:
        return 1 - pow(b - x, 2) / ((b - a) * (b - c))
    else:  # b <= x
        return 1
