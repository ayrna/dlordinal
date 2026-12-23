import pytest
import torch
from torch import nn
from torch.distributions import Binomial

from dlordinal.output_layers import BinomialLayer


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


@pytest.fixture(
    params=[4, 7],
    ids=["4_classes", "7_classes"],
)
def num_classes(request):
    return request.param


@pytest.fixture
def base_config(num_classes):
    """Basic configuration to instantiate the loss."""
    in_features = 10
    return {
        "in_features": in_features,
        "num_classes": num_classes,
    }


@pytest.fixture
def input_data(base_config):
    """Generates a batch of inputs and targets (default to CPU)."""
    batch_size = 4
    num_classes = base_config["num_classes"]
    in_features = base_config["in_features"]
    # Random inputs (features)
    inputs = torch.randn(batch_size, in_features, requires_grad=True)
    # Random targets
    targets = torch.randint(0, num_classes, (batch_size,))
    return inputs, targets


@pytest.fixture
def input_data_on_device(input_data, torch_device):
    """Moves input data to the specified device."""
    inputs, targets = input_data
    inputs = inputs.to(torch_device).detach().requires_grad_(True)
    targets = targets.to(torch_device)
    return inputs, targets


def test_initialization(base_config, torch_device):
    """Tests that the class is instantiated correctly."""
    layer = BinomialLayer(**base_config).to(torch_device)
    assert isinstance(layer, nn.Module)
    assert layer.num_classes == base_config["num_classes"]
    assert layer.p_layer.in_features == base_config["in_features"]
    assert layer.p_layer.out_features == 1


def test_doc_example():
    layer = BinomialLayer(in_features=5, num_classes=3)
    input = torch.randn(2, 5)
    probs = layer(input)
    print(probs)


def test_forward_pass(base_config, input_data_on_device, torch_device):
    """Tests that the forward pass produces valid probabilities."""
    layer = BinomialLayer(**base_config).to(torch_device)
    inputs, _ = input_data_on_device

    probs = layer(inputs)
    assert probs.shape == (inputs.shape[0], base_config["num_classes"])
    assert torch.all(probs >= 0) and torch.all(probs <= 1)
    assert torch.allclose(
        probs.sum(dim=1), torch.ones(inputs.shape[0], device=torch_device)
    )


def test_backward_pass(base_config, input_data_on_device, torch_device):
    """Tests that the backward pass computes gradients without errors."""
    layer = BinomialLayer(**base_config).to(torch_device)
    inputs, targets = input_data_on_device

    probs = layer(inputs)
    loss = -torch.log(probs[torch.arange(inputs.shape[0]), targets]).mean()
    loss.backward()

    assert inputs.grad is not None
    assert layer.p_layer.weight.grad is not None
    assert layer.p_layer.bias.grad is not None


def is_unimodal(p: torch.Tensor) -> bool:
    """
    Checks discrete unimodality for a probability vector.
    """
    p = p.detach().float()

    mode = torch.argmax(p)

    if mode > 0:
        left = p[: mode + 1]
        if not torch.all(left[1:] >= left[:-1] - 1e-6):
            return False

    if mode < len(p) - 1:
        right = p[mode:]
        if not torch.all(right[1:] <= right[:-1] + 1e-6):
            return False

    return True


def test_output_is_unimodal(base_config, input_data_on_device, torch_device):
    layer = BinomialLayer(**base_config).to(torch_device)
    inputs, _ = input_data_on_device
    probs = layer(inputs)

    for i in range(probs.shape[0]):
        assert is_unimodal(probs[i]), f"Not unimodal at sample {i}"


def test_deterministic_forward(base_config, input_data_on_device, torch_device):
    layer = BinomialLayer(**base_config).to(torch_device)
    inputs, _ = input_data_on_device

    out1 = layer(inputs)
    out2 = layer(inputs)

    assert torch.allclose(out1, out2)


def test_deterministic_init(base_config, torch_device):
    torch.manual_seed(42)
    layer1 = BinomialLayer(**base_config).to(torch_device)

    torch.manual_seed(42)
    layer2 = BinomialLayer(**base_config).to(torch_device)

    for p1, p2 in zip(layer1.parameters(), layer2.parameters()):
        assert torch.allclose(p1, p2)


def _layer_with_identity_logit(num_classes, dtype):
    layer = BinomialLayer(in_features=1, num_classes=num_classes).to(dtype)
    with torch.no_grad():
        layer.p_layer.weight.fill_(1.0)
        layer.p_layer.bias.zero_()
    return layer


@pytest.mark.parametrize(
    "z, dtype",
    [(17.0, torch.float32), (20.0, torch.float32), (40.0, torch.float64)],
)
def test_gradient_does_not_vanish_for_large_logits(z, dtype):
    """-log P(y=0) = (J - 1) * softplus(z), so its gradient is (J - 1) * sigmoid(z)."""
    num_classes = 5
    layer = _layer_with_identity_logit(num_classes, dtype)
    x = torch.tensor([[z]], dtype=dtype, requires_grad=True)

    nll = -torch.log(layer(x)[0, 0])
    nll.backward()

    expected = (num_classes - 1) * torch.sigmoid(torch.tensor(z, dtype=dtype))
    assert x.grad.item() == pytest.approx(expected.item(), rel=1e-4)


@pytest.mark.parametrize("num_classes", [2, 5, 10])
def test_output_matches_probs_parametrisation_for_moderate_logits(num_classes):
    layer = _layer_with_identity_logit(num_classes, torch.float32)
    z = torch.linspace(-6.0, 6.0, 13)[:, None]

    with torch.no_grad():
        probs = layer(z)
        p = torch.sigmoid(z)
        k = torch.arange(num_classes, dtype=z.dtype)
        previous = torch.exp(Binomial(total_count=num_classes - 1, probs=p).log_prob(k))

    torch.testing.assert_close(probs, previous, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("num_classes", [2, 5, 10])
def test_log_output_matches_log_of_probabilities(num_classes, torch_device):
    layer = _layer_with_identity_logit(num_classes, torch.float32).to(torch_device)
    z = torch.linspace(-4.0, 4.0, 9, device=torch_device)[:, None]
    probs = layer(z)

    layer.log_output = True
    log_probs = layer(z)

    torch.testing.assert_close(log_probs, torch.log(probs), atol=1e-5, rtol=1e-5)
    # Already normalised, so CrossEntropyLoss sees the same log-probabilities
    torch.testing.assert_close(
        torch.log_softmax(log_probs, dim=1), log_probs, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("z", [12.0, 50.0, 200.0])
def test_log_output_is_finite_when_probabilities_underflow(z):
    num_classes = 10
    layer = BinomialLayer(in_features=1, num_classes=num_classes, log_output=True)
    with torch.no_grad():
        layer.p_layer.weight.fill_(1.0)
        layer.p_layer.bias.zero_()
    x = torch.tensor([[z]], requires_grad=True)

    nll = torch.nn.functional.nll_loss(layer(x), torch.tensor([0]))
    nll.backward()

    # -log P(y=0) = (J - 1) * softplus(z)
    expected = (num_classes - 1) * torch.nn.functional.softplus(torch.tensor(z))
    assert nll.item() == pytest.approx(expected.item(), rel=1e-5)
    expected_grad = (num_classes - 1) * torch.sigmoid(torch.tensor(z))
    assert x.grad.item() == pytest.approx(expected_grad.item(), rel=1e-4)
