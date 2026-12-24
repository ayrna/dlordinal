import re

import pytest
import torch
import torchvision.models as models

from dlordinal.wrappers import OBDECOCModel


@pytest.fixture
def sample_tensor():
    return torch.randn(1, 3, 224, 224)


def test_OBDECOCModel(sample_tensor, device):
    resnet_ecoc = OBDECOCModel(
        num_classes=6,
        base_classifier=models.resnet18(num_classes=100),
        base_n_outputs=100,
    ).to(device)

    sample_tensor = sample_tensor.to(device)
    assert isinstance(resnet_ecoc, OBDECOCModel)
    output_tensor = resnet_ecoc(sample_tensor)
    assert output_tensor.shape[1] == resnet_ecoc.num_classes - 1


def test_predict_from_inputs_documented_attributes(sample_tensor, device):
    model = OBDECOCModel(
        num_classes=6,
        base_classifier=models.resnet18(num_classes=100),
        base_n_outputs=100,
    ).to(device)
    documented = re.findall(
        r"^\s*(\w+) : Tensor$", OBDECOCModel.predict_from_inputs.__doc__, re.M
    )
    assert documented == ["scores", "probas", "label"]
    output = model.predict_from_inputs(sample_tensor.to(device))
    for name in documented:
        assert isinstance(getattr(output, name), torch.Tensor)
