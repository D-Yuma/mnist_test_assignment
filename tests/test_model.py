
import torch

from main import Backbone, LitClassifier


def test_backbone_output_shape():
    model = Backbone()
    x = torch.randn(32, 1, 28, 28)

    output = model(x)

    assert output.shape == (32, 10)


def test_classifier_forward_output_shape():
    model = LitClassifier()
    x = torch.randn(32, 1, 28, 28)

    output = model(x)

    assert output.shape == (32, 10)


def test_training_step_returns_valid_loss():
    model = LitClassifier()

    x = torch.randn(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])
    batch = (x, y)

    loss = model.training_step(batch, 0)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
