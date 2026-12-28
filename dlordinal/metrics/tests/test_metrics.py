import json
import os
from math import sqrt

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import recall_score

from dlordinal.metrics import (
    accuracy_off1,
    amae,
    gmes,
    gmsec,
    mes,
    minimum_sensitivity,
    mmae,
    ranked_probability_score,
    write_array_to_file,
    write_metrics_dict_to_file,
)


def get_type_convert_lambdas():
    """
    Generate a list of lambda functions that convert input data to different tensor formats.

    This utility function creates multiple lambda functions for testing purposes, each converting
    input data into different tensor representations including numpy arrays, PyTorch tensors,
    and CUDA tensors (if available).

    Returns
    -------
    list of callable
        A list of lambda functions, where each lambda accepts input data and returns it
        converted to a specific format:
        - numpy.ndarray: Converts input to numpy array
        - torch.Tensor: Converts input to PyTorch tensor (CPU)
        - torch.Tensor with requires_grad=True: Converts input to PyTorch tensor with gradient tracking (CPU)
        - torch.Tensor on CUDA: Converts input to PyTorch tensor on GPU (if CUDA available)
        - torch.Tensor with requires_grad=True on CUDA: Converts input to PyTorch tensor with gradient tracking on GPU (if CUDA available)

    Examples
    --------
    >>> lambdas = get_type_convert_lambdas()
    >>> data = [1, 2, 3]
    >>> numpy_result = lambdas[0](data)  # Returns numpy array
    >>> torch_result = lambdas[1](data)  # Returns torch tensor on CPU
    """
    lambdas = []
    # numpy array
    lambdas.append(lambda x: np.array(x))
    # torch tensor
    lambdas.append(lambda x: torch.tensor(x))
    # torch tensor with grad
    lambdas.append(lambda x: torch.tensor(x, dtype=torch.float32, requires_grad=True))
    if torch.cuda.is_available():
        # torch tensor on cuda
        lambdas.append(lambda x: torch.tensor(x).cuda())
        # torch tensor with grad on cuda
        lambdas.append(
            lambda x: torch.tensor(x, dtype=torch.float32, requires_grad=True).cuda()
        )
    return lambdas


def run_metric_test(metric_fn, y_true, y_pred, expected_result, rel=1e-6):
    """
    Test a metric function across multiple input data types.

    This function validates that a metric function produces the expected result
    when given different input data type conversions (e.g., list, numpy array, tensor).

    Args:
        metric_fn (callable): The metric function to test. Should accept y_true and y_pred.
        y_true (array-like): Ground truth values.
        y_pred (array-like): Predicted values.
        expected_result (float): The expected metric result.
        rel (float, optional): Relative tolerance for comparison. Defaults to 1e-6.

    Raises:
        AssertionError: If the metric result does not match the expected result
                        within the specified relative tolerance for any type conversion.
    """
    input_lambdas = get_type_convert_lambdas()
    for type_convert_fn in input_lambdas:
        y_t = type_convert_fn(y_true)
        y_p = type_convert_fn(y_pred)
        result = metric_fn(y_t, y_p)
        assert result == pytest.approx(expected_result, rel=rel)


def test_ranked_probability_score():
    y_true = np.array([0, 0, 3, 2])
    y_pred = np.array(
        [
            [0.2, 0.4, 0.2, 0.2],
            [0.7, 0.1, 0.1, 0.1],
            [0.5, 0.05, 0.1, 0.35],
            [0.1, 0.05, 0.65, 0.2],
        ]
    )
    expected_result = 0.506875

    run_metric_test(ranked_probability_score, y_true, y_pred, expected_result)


def test_minimum_sensitivity():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    expected_result = 0.5
    run_metric_test(minimum_sensitivity, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    expected_result = 1.0
    run_metric_test(minimum_sensitivity, y_true, y_pred, expected_result)


def test_accuracy_off1():
    y_true = np.array([0, 1, 2, 3, 4, 5])
    y_pred = np.array([1, 2, 3, 4, 5, 0])
    expected_result = 0.8333333333333334
    run_metric_test(accuracy_off1, y_true, y_pred, expected_result)

    y_true = np.array([0, 1, 2, 3, 4])
    y_pred = np.array([0, 2, 1, 4, 3])
    expected_result = 1.0
    run_metric_test(accuracy_off1, y_true, y_pred, expected_result)


def test_gmsec():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = np.sqrt(sensitivities[0] * sensitivities[-1])
    run_metric_test(gmsec, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = np.sqrt(sensitivities[0] * sensitivities[-1])
    run_metric_test(gmsec, y_true, y_pred, expected_result)


def test_amae():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    expected_result = 0.5
    run_metric_test(amae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    expected_result = 0.0
    run_metric_test(amae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 2, 1])
    y_pred = np.array([0, 2, 0, 1])
    expected_result = 1.0
    run_metric_test(amae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 2, 1, 3])
    y_pred = np.array([2, 2, 0, 3, 1])
    expected_result = 2.0
    run_metric_test(amae, y_true, y_pred, expected_result)

    # Test using one-hot and probabilities
    y_true = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    expected_result = 0.5
    run_metric_test(amae, y_true, y_pred, expected_result)

    y_true = np.array([0, 1, 2, 3, 3])
    y_pred = np.array([0, 1, 2, 3, 4])
    expected_result = 0.125
    run_metric_test(amae, y_true, y_pred, expected_result)


def test_mmae():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    expected_result = 0.5
    run_metric_test(mmae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    expected_result = 0.0
    run_metric_test(mmae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 2, 1])
    y_pred = np.array([0, 2, 0, 1])
    expected_result = 2.0
    run_metric_test(mmae, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 2, 1, 3])
    y_pred = np.array([2, 2, 0, 3, 1])
    expected_result = 2.0
    run_metric_test(mmae, y_true, y_pred, expected_result)

    # Test using one-hot and probabilities
    y_true = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    expected_result = 0.5
    run_metric_test(mmae, y_true, y_pred, expected_result)

    y_true = np.array([0, 1, 2, 3, 3])
    y_pred = np.array([0, 1, 2, 3, 4])
    expected_result = 0.5
    run_metric_test(mmae, y_true, y_pred, expected_result)


def test_mes():
    # arithmetic mean of extreme class sensitivities
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = (sensitivities[0] + sensitivities[-1]) / 2.0
    run_metric_test(mes, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = (sensitivities[0] + sensitivities[-1]) / 2.0
    run_metric_test(mes, y_true, y_pred, expected_result)


def test_gmes():
    # geometric mean of extreme class sensitivities
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = sqrt(sensitivities[0] * sensitivities[-1])
    run_metric_test(gmes, y_true, y_pred, expected_result)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    sensitivities = recall_score(y_true, y_pred, average=None)
    expected_result = sqrt(sensitivities[0] * sensitivities[-1])
    run_metric_test(gmes, y_true, y_pred, expected_result)


def test_write_metrics_dict_to_file():
    metrics = {"acc": 0.5, "gmsec": 0.25}
    path_str = "test_results.txt"
    write_metrics_dict_to_file(metrics, path_str)
    with open(path_str, "r") as f:
        lines = f.read().splitlines()
        assert lines[0] == "acc,gmsec"
        assert lines[1] == "0.5,0.25"
    os.remove(path_str)


def test_write_metrics_dict_to_file_read_back(tmp_path):
    path = tmp_path / "results.txt"
    write_metrics_dict_to_file({"acc": 0.5, "gmsec": 0.25}, str(path))
    write_metrics_dict_to_file({"acc": 0.75, "gmsec": 0.125}, str(path))
    df = pd.read_csv(path)
    assert list(df.columns) == ["acc", "gmsec"]
    assert df.shape == (2, 2)
    assert df["acc"].tolist() == [0.5, 0.75]
    assert df["gmsec"].tolist() == [0.25, 0.125]


def test_write_metrics_dict_to_file_filter(tmp_path):
    path = tmp_path / "results.txt"
    metrics = {"acc": 0.5, "gmsec": 0.25}
    only_acc = lambda name, value: name == "acc"  # noqa: E731
    write_metrics_dict_to_file(metrics, str(path), filter_fn=only_acc)
    write_metrics_dict_to_file(metrics, str(path), filter_fn=only_acc)
    df = pd.read_csv(path)
    assert list(df.columns) == ["acc"]
    assert df["acc"].tolist() == [0.5, 0.5]


def test_write_metrics_dict_to_file_different_keys(tmp_path):
    path = tmp_path / "results.txt"
    write_metrics_dict_to_file({"acc": 0.5, "gmsec": 0.25}, str(path))
    with pytest.raises(ValueError, match="header"):
        write_metrics_dict_to_file(
            {"acc": 0.5, "gmsec": 0.25},
            str(path),
            filter_fn=lambda name, value: name == "gmsec",
        )
    with pytest.raises(ValueError, match="header"):
        write_metrics_dict_to_file({"gmsec": 0.25, "acc": 0.5}, str(path))
    assert path.read_text().splitlines() == ["acc,gmsec", "0.5,0.25"]


def test_write_metrics_dict_to_file_append_to_old_format(tmp_path):
    # Files written by dlordinal <= 2.7.0 have a comma after every field
    path = tmp_path / "results.txt"
    path.write_text("acc,gmsec,\n0.5,0.25,\n")
    write_metrics_dict_to_file({"acc": 0.75, "gmsec": 0.125}, str(path))
    assert path.read_text() == "acc,gmsec,\n0.5,0.25,\n0.75,0.125,\n"
    with pytest.raises(ValueError, match="header"):
        write_metrics_dict_to_file({"acc": 0.75}, str(path))
    assert path.read_text() == "acc,gmsec,\n0.5,0.25,\n0.75,0.125,\n"


def test_write_metrics_dict_to_file_empty_file(tmp_path):
    path = tmp_path / "results.txt"
    path.touch()
    write_metrics_dict_to_file({"acc": 0.5, "gmsec": 0.25}, str(path))
    assert path.read_text() == "acc,gmsec\n0.5,0.25\n"


def test_write_metrics_dict_to_file_name_with_comma(tmp_path):
    path = tmp_path / "results.txt"
    for value in (0.5, 0.75):
        write_metrics_dict_to_file({"f1, macro": value, "acc": 0.25}, str(path))
    df = pd.read_csv(path)
    assert list(df.columns) == ["f1, macro", "acc"]
    assert df["f1, macro"].tolist() == [0.5, 0.75]


@pytest.mark.parametrize(
    "metric", [accuracy_off1, amae, gmes, gmsec, mes, minimum_sensitivity, mmae]
)
def test_empty_labels_raise_value_error(metric):
    empty = np.array([], dtype=int)
    with pytest.raises(ValueError, match="at least one sample"):
        metric(empty, empty)


def test_ranked_probability_score_empty_input():
    with pytest.raises(ValueError, match="at least one sample"):
        ranked_probability_score(np.array([], dtype=int), np.empty((0, 3)))


def test_write_array_to_file():
    array = np.array([0, 1, 2])
    path_str = "test_results.json"
    id_str = "array"
    write_array_to_file(array, path_str, id_str)
    with open(path_str, "r") as f:
        data = json.load(f)
        assert data[id_str] == array.tolist()
    os.remove(path_str)


def test_ranked_probability_score_matches_per_sample_definition():
    rng = np.random.default_rng(0)
    y_proba = rng.dirichlet(np.ones(5), size=200)
    y_true = rng.integers(0, 5, size=200)
    expected = np.mean(
        [
            np.sum((np.cumsum(p) - np.cumsum(np.eye(5)[y])) ** 2)
            for y, p in zip(y_true, y_proba)
        ]
    )
    assert ranked_probability_score(y_true, y_proba) == pytest.approx(expected)


def test_ranked_probability_score_rejects_out_of_range_labels():
    y_proba = np.full((2, 3), 1 / 3)
    with pytest.raises(ValueError):
        ranked_probability_score(np.array([0, 3]), y_proba)
    with pytest.raises(ValueError):
        ranked_probability_score(np.array([0, -1]), y_proba)


def test_accuracy_off1_classes_absent_from_y_true():
    # Class 1 is absent from y_true: classes 0 and 2 must not count as adjacent
    run_metric_test(accuracy_off1, [0, 2, 2], [2, 2, 2], 2 / 3)
    # The prediction 3 is absent from y_true: it must still count as an error
    run_metric_test(accuracy_off1, [0, 0, 1], [0, 0, 3], 2 / 3)


def test_accuracy_off1_explicit_labels():
    labels = [0, 1, 2, 3]
    assert accuracy_off1([0, 2, 2], [2, 2, 2], labels=labels) == pytest.approx(2 / 3)
    # Adjacency follows the order of the labels list
    assert accuracy_off1(["a", "c"], ["b", "b"], labels=["a", "b", "c"]) == 1.0
    with pytest.raises(ValueError):
        accuracy_off1([0, 1], [0, 5], labels=labels)


def test_amae_mmae_use_label_distances():
    # Class 2 is absent from both arrays: the error 1 -> 3 is 2, not 1
    y_true = np.array([0, 1, 3, 3])
    y_pred = np.array([0, 3, 3, 3])
    run_metric_test(amae, y_true, y_pred, 2 / 3)
    run_metric_test(mmae, y_true, y_pred, 2.0)


def test_sensitivity_metrics_ignore_labels_absent_from_y_true():
    # The prediction 2 never occurs in y_true and has no sensitivity
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 2])
    run_metric_test(minimum_sensitivity, y_true, y_pred, 0.5)
    run_metric_test(gmsec, y_true, y_pred, np.sqrt(0.5))
    run_metric_test(mes, y_true, y_pred, 0.75)
    run_metric_test(gmes, y_true, y_pred, np.sqrt(0.5))


@pytest.mark.parametrize("metric", [mes, gmes, gmsec, minimum_sensitivity])
def test_sensitivity_metrics_accept_probabilities(metric):
    y_true = np.array([0, 1, 2])
    y_proba = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    run_metric_test(metric, y_true, y_proba, 1.0)


@pytest.mark.parametrize(
    "metric", [accuracy_off1, amae, mmae, minimum_sensitivity, gmsec, mes, gmes]
)
def test_metrics_accept_label_columns(metric):
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3, 0, 2, 3, 3])
    expected = metric(y_true, y_pred)

    run_metric_test(metric, y_true[:, None], y_pred, expected)
    run_metric_test(metric, y_true, y_pred[:, None], expected)
    run_metric_test(metric, y_true[:, None], y_pred[:, None], expected)


def test_ranked_probability_score_accepts_label_columns():
    y_true = np.array([[0], [0], [3], [2]])
    y_proba = np.array(
        [
            [0.2, 0.4, 0.2, 0.2],
            [0.7, 0.1, 0.1, 0.1],
            [0.5, 0.05, 0.1, 0.35],
            [0.1, 0.05, 0.65, 0.2],
        ]
    )
    run_metric_test(ranked_probability_score, y_true, y_proba, 0.506875)
    run_metric_test(ranked_probability_score, np.zeros((3, 1)), np.ones((3, 1)), 0)


def test_metrics_reject_higher_rank_inputs():
    y_true = np.array([0, 1])
    y_proba = np.eye(2)

    with pytest.raises(ValueError, match="at most two dimensions"):
        amae(y_true[:, None, None], y_true)
    with pytest.raises(ValueError, match="at most two dimensions"):
        amae(y_true, y_proba[:, :, None])
    with pytest.raises(ValueError, match="at most two dimensions"):
        ranked_probability_score(y_true[:, None, None], y_proba)
    with pytest.raises(ValueError, match="two-dimensional array"):
        ranked_probability_score(y_true, y_proba[:, :, None])


_DTYPE_Y_TRUE = [0, 1, 2, 3, 0, 1, 2, 3]
_DTYPE_Y_PRED = [0, 1, 2, 3, 1, 2, 3, 2]


@pytest.mark.parametrize(
    "metric", [accuracy_off1, amae, mmae, minimum_sensitivity, gmsec, mes, gmes]
)
def test_metrics_label_dtype_independent(metric):
    expected = metric(np.array(_DTYPE_Y_TRUE), np.array(_DTYPE_Y_PRED))
    for dtype in [np.uint8, np.uint16, np.uint32, np.int32, np.int64, np.float64]:
        y_true = np.array(_DTYPE_Y_TRUE, dtype=dtype)
        y_pred = np.array(_DTYPE_Y_PRED, dtype=dtype)
        assert metric(y_true, y_pred) == pytest.approx(expected), dtype
    for dtype in [torch.uint8, torch.int32, torch.int64, torch.float32]:
        y_true = torch.tensor(_DTYPE_Y_TRUE, dtype=dtype)
        y_pred = torch.tensor(_DTYPE_Y_PRED, dtype=dtype)
        assert metric(y_true, y_pred) == pytest.approx(expected), dtype


def test_amae_unsigned_labels_do_not_wrap_around():
    y_true = np.array(_DTYPE_Y_TRUE, dtype=np.uint8)
    y_pred = np.array(_DTYPE_Y_PRED, dtype=np.uint8)
    assert amae(y_true, y_pred) == pytest.approx(0.5)
    assert amae(y_true[:, None], y_pred[:, None]) == pytest.approx(0.5)


@pytest.mark.parametrize("convert", [np.asarray, torch.tensor])
def test_metrics_accept_boolean_labels(convert):
    y_true = convert([True, False, True])
    y_pred = convert([True, True, True])
    assert amae(y_true, y_pred) == pytest.approx(0.5)
    assert mmae(y_true, y_pred) == pytest.approx(1.0)
    assert accuracy_off1(y_true, y_pred) == pytest.approx(1.0)
    assert accuracy_off1(y_true, y_pred, labels=[False, True]) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", [amae, mmae, accuracy_off1])
def test_metrics_reject_inconsistent_lengths(metric):
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        metric(np.array([0, 1, 2, 3]), np.array([0]))


@pytest.mark.parametrize("n_samples", [2, 4])
def test_ranked_probability_score_rejects_inconsistent_lengths(n_samples):
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        ranked_probability_score(np.zeros(n_samples, dtype=int), np.eye(3))


@pytest.mark.parametrize("dtype", [str, object])
@pytest.mark.parametrize("metric", [amae, mmae, accuracy_off1])
def test_metrics_reject_string_labels(metric, dtype):
    y = np.array(["low", "high"], dtype=dtype)
    with pytest.raises(ValueError, match="only defined for numeric labels"):
        metric(y, y)


@pytest.mark.parametrize("metric", [amae, mmae, accuracy_off1])
def test_metrics_reject_nan_labels(metric):
    y_true = np.array([0, 1, np.nan, 2])
    y_pred = np.array([0, 1, 2, 2])
    with pytest.raises(ValueError, match="contains NaN"):
        metric(y_true, y_pred)
    with pytest.raises(ValueError, match="contains NaN"):
        metric(y_pred, y_true)
