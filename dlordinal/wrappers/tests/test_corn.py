import numpy as np
import pytest
import torch
from sklearn.metrics import accuracy_score

# Assuming CORNClassifierWrapper is available
from dlordinal.wrappers import CORNClassifierWrapper


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ]
)
def torch_device(request):
    """Fixture to parametrize tests across 'cpu' and 'cuda' (if available)."""
    return torch.device(request.param)


# --- Mock for the base classifier ---
class MockClassifier:
    """Mock classifier with required methods, an extra attribute, and __call__."""

    def __init__(self, logits_output, device):
        # Move logits to the test device
        self._logits_output = logits_output.to(device)
        self.some_attribute = 42  # Attribute to test delegation

    def predict(self, X):
        # This method is not used by the wrapper, but is required
        raise NotImplementedError("Mock predict not implemented")

    def predict_proba(self, X):
        # Returns the CORN logits that the wrapper will process
        return self._logits_output

    def __call__(self, X):
        """Mock the PyTorch forward pass, returning raw logits for loss calculation."""
        # For testing, we just return the pre-set logits, ignoring the input X
        return self._logits_output.clone()


# --- Initialization Tests ---


def test_initialization_success(torch_device):
    """Tests that initialization succeeds and the default threshold is 0.5."""
    mock_classifier = MockClassifier(torch.empty(0), device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier)
    assert wrapper.classifier == mock_classifier
    # Check default threshold
    assert wrapper.threshold == 0.5


def test_initialization_with_custom_threshold(torch_device):
    """Tests that initialization succeeds with a custom threshold."""
    mock_classifier = MockClassifier(torch.empty(0), device=torch_device)
    custom_threshold = 0.8
    wrapper = CORNClassifierWrapper(mock_classifier, threshold=custom_threshold)
    assert wrapper.threshold == custom_threshold


def test_initialization_failure_missing_predict():
    """Tests that initialization fails if 'predict' is missing."""

    class BadClassifier:
        def predict_proba(self, X):
            return None

    with pytest.raises(
        ValueError,
        match="The classifier must implement 'predict' and 'predict_proba' methods.",
    ):
        CORNClassifierWrapper(BadClassifier())


def test_initialization_failure_missing_predict_proba():
    """Tests that initialization fails if 'predict_proba' is missing."""

    class BadClassifier:
        def predict(self, X):
            return None

    with pytest.raises(
        ValueError,
        match="The classifier must implement 'predict' and 'predict_proba' methods.",
    ):
        CORNClassifierWrapper(BadClassifier())


def test_initialization_failure_invalid_threshold():
    """Tests that initialization fails if the threshold is outside [0, 1]."""
    mock_classifier = MockClassifier(torch.empty(0), device="cpu")
    with pytest.raises(
        ValueError,
        match="Threshold must be between 0.0 and 1.0.",
    ):
        CORNClassifierWrapper(mock_classifier, threshold=1.1)


# --- Attribute Delegation Tests ---
def test_attribute_delegation(torch_device):
    """Tests that attributes are correctly delegated to the wrapped classifier."""
    mock_classifier = MockClassifier(torch.empty(0), device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier)

    # Check if an attribute that only exists in the mock is accessible via the wrapper
    assert wrapper.some_attribute == 42


# --- `predict_proba` Tests (CORN Logic with Threshold) ---
# Parameters for logic tests: (input_logits, threshold, expected_probs)
@pytest.mark.parametrize(
    "input_logits, threshold, expected_probs",
    [
        # Case 1 (Default Threshold 0.5): All negative -> Class 0
        (
            torch.tensor([[-5.0, -5.0, -5.0]], dtype=torch.float32),
            0.5,
            np.array([[1.0, 0.0, 0.0, 0.0]]),
        ),
        # Case 2 (Default Threshold 0.5): Logits -> Class 1
        # Sigmoids: [~0.95, ~0.05, ~0.05] -> CumProd P(y>=k) > 0.5: [T, F, F] -> Sum=1
        (
            torch.tensor([[3.0, -3.0, -3.0]], dtype=torch.float32),
            0.5,
            np.array([[0.0, 1.0, 0.0, 0.0]]),
        ),
        # Case 3 (Custom Threshold 0.9): Same logits as Case 2.
        # P(y>=1) ~ 0.95. Since 0.95 > 0.9, the result is still Class 1.
        (
            torch.tensor([[3.0, -3.0, -3.0]], dtype=torch.float32),
            0.9,
            np.array([[0.0, 1.0, 0.0, 0.0]]),
        ),
        # Case 4 (Custom Threshold 0.99): Same logits as Case 2.
        # P(y>=1) ~ 0.95. Since 0.95 < 0.99, P(y>=1) fails. Result is Class 0.
        (
            torch.tensor([[3.0, -3.0, -3.0]], dtype=torch.float32),
            0.99,
            np.array([[1.0, 0.0, 0.0, 0.0]]),
        ),
        # Case 5 (Default Threshold 0.5): Logits -> Class 2
        # Sigmoids: [~0.95, ~0.95, ~0.05] -> CumProd P(y>=k) > 0.5: [T, T, F] -> Sum=2
        (
            torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32),
            0.5,
            np.array([[0.0, 0.0, 1.0, 0.0]]),
        ),
        # Case 6 (Custom Threshold 0.9): Same logits as Case 5.
        # CumProd P(y>=1)~0.95 > 0.9 (T). CumProd P(y>=2)~0.9025 > 0.9 (T).
        # Result is Class 2.
        (
            torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32),
            0.9,
            np.array([[0.0, 0.0, 1.0, 0.0]]),
        ),
        # Case 7 (Custom Threshold 0.92): Same logits as Case 5.
        # CumProd P(y>=1)~0.95 (T). CumProd P(y>=2)~0.9025 < 0.92 (F).
        # Result is Class 1.
        (
            torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32),
            0.92,
            np.array([[0.0, 1.0, 0.0, 0.0]]),
        ),
        # Case 8 (Default 0.5): All positive -> Class N (Class 3)
        (
            torch.tensor([[3.0, 3.0, 3.0]], dtype=torch.float32),
            0.5,
            np.array([[0.0, 0.0, 0.0, 1.0]]),
        ),
    ],
)
def test_predict_corn_logic(input_logits, threshold, expected_probs, torch_device):
    """Tests that predict correctly applies the CORN logic using
    a variable threshold on the specified device. ``expected_probs`` is the one-hot
    encoding of the expected class."""

    # Initialize mock and wrapper with the specific threshold
    mock_classifier = MockClassifier(input_logits, device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier, threshold=threshold)

    # X is irrelevant for the mock
    X_dummy = None
    predicted_labels = wrapper.predict(X_dummy)

    assert np.array_equal(predicted_labels, expected_probs.argmax(axis=1))


@pytest.mark.parametrize(
    "input_logits",
    [
        torch.tensor([[-5.0, -5.0, -5.0]]),
        torch.tensor([[3.0, -3.0, -3.0], [3.0, 3.0, -3.0], [0.2, -0.4, 1.3]]),
        torch.tensor([[50.0, 50.0, 50.0, 50.0]]),
    ],
)
def test_predict_proba_returns_corn_class_probabilities(input_logits, torch_device):
    """predict_proba returns P(y=k) = P(y>k-1) - P(y>k), with
    P(y>k) = prod_{i<=k} sigmoid(z_i)."""
    mock_classifier = MockClassifier(input_logits, device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier)

    result_probs = wrapper.predict_proba(None)

    cum = np.cumprod(1 / (1 + np.exp(-input_logits.double().numpy())), axis=1)
    n = cum.shape[0]
    expected = np.hstack([np.ones((n, 1)), cum]) - np.hstack([cum, np.zeros((n, 1))])

    assert isinstance(result_probs, np.ndarray)
    assert result_probs.dtype == np.float32
    assert result_probs.shape == (n, input_logits.shape[1] + 1)
    assert np.all(result_probs >= 0)
    assert np.allclose(result_probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(result_probs, expected, atol=1e-6)


def test_wrapper_can_be_pickled_and_deep_copied():
    """__getattr__ delegation must not recurse while the wrapper is rebuilt."""
    import copy
    import pickle

    wrapper = CORNClassifierWrapper(
        MockClassifier(torch.zeros(1, 3), device="cpu"), threshold=0.7
    )
    for clone in (copy.deepcopy(wrapper), pickle.loads(pickle.dumps(wrapper))):
        assert clone.threshold == 0.7
        assert isinstance(clone.classifier, MockClassifier)
        assert clone.some_attribute == 42


# --- `predict` Tests ---
def test_predict_correct_argmax(torch_device):
    """Tests that predict returns the index with the highest probability
    using the default threshold (Class 2)."""

    # Logits for a 4-class sample (0 to 3).
    # Expected Class: 2 (using default threshold 0.5)
    input_logits = torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32)

    mock_classifier = MockClassifier(input_logits, device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier)  # Uses default threshold 0.5

    X_dummy = None
    predicted_labels = wrapper.predict(X_dummy)

    # The output of predict must be a NumPy array
    assert isinstance(predicted_labels, np.ndarray)
    assert predicted_labels.dtype == np.int64

    # The predicted class is 2
    assert np.array_equal(predicted_labels, np.array([2]))


def test_predict_with_custom_threshold(torch_device):
    """Tests that predict returns the correct class when using a
    custom threshold (Example 7 logic)."""

    # Logits from Case 7: CumProd P(y>=2)~0.9025
    input_logits = torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32)

    # Threshold 0.92: P(y>=2) fails (0.9025 < 0.92). Prediction should drop to Class 1.
    custom_threshold = 0.92

    mock_classifier = MockClassifier(input_logits, device=torch_device)
    wrapper = CORNClassifierWrapper(mock_classifier, threshold=custom_threshold)

    X_dummy = None
    predicted_labels = wrapper.predict(X_dummy)

    # Expected class is 1
    assert np.array_equal(predicted_labels, np.array([1]))


@pytest.mark.parametrize(
    "input_logits",
    [
        # Simple case: 4 classes (3 logits)
        torch.tensor([[-1.0, 0.5, 2.0]], dtype=torch.float32),
        # Multi-sample case: 6 classes (5 logits)
        torch.tensor(
            [[3.0, 3.0, 3.0, 3.0, -3.0], [-3.0, 3.0, 3.0, 3.0, 3.0]],
            dtype=torch.float32,
        ),
    ],
)
def test_call_delegation_returns_raw_logits(input_logits, torch_device):
    """Tests that calling the wrapper directly delegates the call to the
    underlying classifier, returning raw logits (used during loss calculation)."""

    # Initialize mock and wrapper
    mock_classifier = MockClassifier(input_logits, device=torch_device)

    # The wrapper must be modified to delegate __call__
    # (e.g., via a manual __call__ method)
    # Since the original wrapper didn't have __call__, this test only passes
    # if the wrapper is fixed to delegate this method.
    wrapper = CORNClassifierWrapper(mock_classifier)

    X_dummy = torch.empty(0)  # Input is ignored by mock

    # Call the wrapper directly: wrapper(X)
    result_logits = wrapper(X_dummy)

    # The result should be the raw logits, not processed probabilities
    # (no sigmoid, no aggregation)
    assert torch.equal(result_logits.cpu(), input_logits.cpu())
    assert result_logits.shape == input_logits.shape
    assert result_logits.dtype == torch.float32


def test_call_method_exists():
    """Tests that the __call__ method exists on the wrapper (either directly
    or via delegation/__getattr__) to prevent TypeError during fit."""

    # We must use a mock that is callable itself
    class CallableMock:
        def predict(self, X):
            return None

        def predict_proba(self, X):
            return torch.empty(0)

        def __call__(self, X):
            return torch.empty(0)

    wrapper = CORNClassifierWrapper(CallableMock())

    # Test that the wrapper instance is callable
    assert callable(wrapper)


# --- `score` Tests ---
def test_score_uses_wrapper_predict_not_wrapped_classifier_score(torch_device):
    """score must be the accuracy of the CORN predict, not the forwarded score."""
    logits = torch.tensor(
        [[10.0, 10.0, 10.0], [10.0, -10.0, -10.0], [-10.0, -10.0, -10.0]]
    )

    class ScoringClassifier(MockClassifier):
        def score(self, X, y):
            return -1.0

    wrapper = CORNClassifierWrapper(ScoringClassifier(logits, torch_device))
    y = np.array([3, 1, 2])

    # CORN predictions are [3, 1, 0]
    assert wrapper.score(None, y) == accuracy_score(y, wrapper.predict(None))
    assert wrapper.score(None, y) == pytest.approx(2 / 3)
    sample_weight = np.array([1.0, 1.0, 2.0])
    assert wrapper.score(None, y, sample_weight=sample_weight) == pytest.approx(
        accuracy_score(y, wrapper.predict(None), sample_weight=sample_weight)
    )


def test_score_with_skorch_net_matches_predict_accuracy():
    skorch = pytest.importorskip("skorch")

    from dlordinal.losses import CORNLoss

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    num_classes = 4
    X = rng.normal(size=(200, 3)).astype(np.float32)
    latent = X @ np.array([1.5, -1.0, 0.5]) + rng.normal(scale=0.3, size=200)
    y = np.digitize(latent, np.quantile(latent, [0.25, 0.5, 0.75])).astype(np.int64)
    net = skorch.NeuralNetClassifier(
        torch.nn.Sequential(
            torch.nn.Linear(3, 8), torch.nn.ReLU(), torch.nn.Linear(8, num_classes - 1)
        ),
        criterion=CORNLoss(num_classes=num_classes),
        max_epochs=30,
        lr=0.1,
        train_split=None,
        verbose=0,
    )
    net.fit(X, y)
    wrapper = CORNClassifierWrapper(net)

    assert wrapper.score(X, y) == accuracy_score(y, wrapper.predict(X))
