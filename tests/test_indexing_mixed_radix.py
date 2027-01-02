"""Regression coverage for native mixed-radix integer index encoding."""
import itertools
import math

import numpy as np

from QAssemble.utility.Common import Indexing


def test_asymmetric_integer_coordinates_match_fortran_order():
    dims = (2, 3, 4)
    for point in itertools.product(*(range(d) for d in dims)):
        digits = list(point)
        flat, returned = Indexing(math.prod(dims), len(dims), dims, 1, None, digits)
        assert type(flat) is int
        assert flat == np.ravel_multi_index(point, dims, order="F")
        assert returned is digits and tuple(digits) == point
        out = [-1] * len(dims)
        _, decoded = Indexing(math.prod(dims), len(dims), dims, 0, flat, out)
        assert decoded is out and tuple(out) == point


def test_numpy_integer_dimensions_keep_scalar_type_and_inputs():
    dims = np.array([2, 1, 4], dtype=np.int64)
    digits = [np.int64(1), np.int64(0), np.int64(3)]
    before = dims.tobytes()
    flat, returned = Indexing(8, 3, dims, 1, None, digits)
    assert type(flat) is np.int64 and flat == 7
    assert returned is digits and digits == [1, 0, 3]
    assert dims.tobytes() == before


def test_unit_shape_and_original_mismatch_behavior(capsys):
    digits = [0]
    flat, returned = Indexing(1, 1, [1], 1, None, digits)
    assert flat == 0 and type(flat) is int and returned is digits
    assert Indexing(2, 1, [1], 1, None, digits) is None
    assert capsys.readouterr().out == "array_division wrong\n"
