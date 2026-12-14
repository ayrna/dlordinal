import numpy as np
import pytest

from dlordinal.soft_labelling import get_triangular_soft_labels


def test_get_triangular_soft_labels():
    # Case 1
    n = 5
    alpha2 = 0.01
    verbose = 0

    result = get_triangular_soft_labels(n, alpha2, verbose)

    expected_result = [
        [0.98845494, 0.01154505, 0.0, 0.0, 0.0],
        [0.01, 0.98, 0.01, 0.0, 0.0],
        [0.0, 0.01, 0.98, 0.01, 0.0],
        [0.0, 0.0, 0.01, 0.98, 0.01],
        [0.0, 0.0, 0.0, 0.00505524, 0.99494475],
    ]

    assert isinstance(result, np.ndarray)
    assert result.shape == (n, n)

    # Sum of probabilities in each row should be approximately 1
    row_sums = np.sum(result, axis=1)
    for row_sum in row_sums:
        assert row_sum == pytest.approx(1.0, abs=1e-6)

    # Individual probabilities should be within [0, 1]
    assert np.all(result >= 0) and np.all(result <= 1)

    # Verfies that result is equal to expected_result with tolerance
    np.testing.assert_allclose(result, expected_result, rtol=1e-6)

    # Case 2
    n = 7
    alpha2 = 0.01
    verbose = 0

    result = get_triangular_soft_labels(n, alpha2, verbose)

    expected_result = [
        [0.98845494, 0.01154505, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.01, 0.98, 0.01, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.01, 0.98, 0.01, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.01, 0.98, 0.01, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.01, 0.98, 0.01, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.01, 0.98, 0.01],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.00654182, 0.99345816],
    ]

    assert isinstance(result, np.ndarray)
    assert result.shape == (n, n)

    # Sum of probabilities in each row should be approximately 1
    row_sums = np.sum(result, axis=1)
    for row_sum in row_sums:
        assert row_sum == pytest.approx(1.0, abs=1e-6)

    # Individual probabilities should be within [0, 1]
    assert np.all(result >= 0) and np.all(result <= 1)

    # Verfies that result is equal to expected_result with tolerance
    np.testing.assert_allclose(result, expected_result, rtol=1e-6)


def test_get_triangular_soft_labels_verbose():
    # Case 1
    n = 4
    alpha2 = 0.01
    verbose = 4

    result = get_triangular_soft_labels(n, alpha2, verbose)

    expected_result = [
        [
            0.98845495,
            0.01154505,
            0.0,
            0.0,
        ],
        [
            0.01,
            0.98,
            0.01,
            0.0,
        ],
        [
            0.0,
            0.01,
            0.98,
            0.01,
        ],
        [0.0, 0.0, 0.00396503, 0.99603496],
    ]

    np.testing.assert_allclose(result, expected_result, rtol=1e-6)


@pytest.mark.parametrize("J", [3, 5, 8])
@pytest.mark.parametrize("alpha2", np.linspace(0.0, 2 / 9, 7))
def test_get_triangular_soft_labels_valid_alpha2_range(J, alpha2):
    result = get_triangular_soft_labels(J, alpha2)

    np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=1e-7)
    assert np.all(result >= -1e-12)
    for j in range(1, J - 1):
        assert result[j, j - 1] == pytest.approx(alpha2, abs=1e-7)
        assert result[j, j + 1] == pytest.approx(alpha2, abs=1e-7)
        assert result[j, j] == pytest.approx(1 - 2 * alpha2, abs=1e-7)
        assert np.count_nonzero(result[j] > 1e-12) <= 3


@pytest.mark.parametrize("J", [3, 5, 8])
@pytest.mark.parametrize("alpha2", [0.25, 0.5, 1.0])
def test_get_triangular_soft_labels_alpha2_too_large(J, alpha2):
    with pytest.raises(ValueError, match="2/9"):
        get_triangular_soft_labels(J, alpha2)


def test_get_triangular_soft_labels_two_classes_unchanged():
    result = get_triangular_soft_labels(2, 0.5)
    assert result.shape == (2, 2)
