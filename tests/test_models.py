import pytest
import torch

from trajectory_forecasting.models import ConstantVelocity, GRUForecaster, TemporalTransformer, speeds_from_helper
from trajectory_forecasting.models.common import SCALE_METRES


@pytest.fixture
def observations():
    generator = torch.Generator().manual_seed(413)
    past = torch.randn(4, 5, 2, generator=generator)
    mask = torch.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1.]])
    past[mask == 0] = 0
    past[:, -1] = 0
    return past, mask


@pytest.mark.parametrize("model_class", [GRUForecaster, TemporalTransformer])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_shapes_units_and_batch_independence(model_class, batch_size, observations):
    torch.manual_seed(0)
    model = model_class().eval()
    past, mask = (a[:batch_size] for a in observations)
    with torch.no_grad():
        prediction = model(past, mask)
        scaled = model.forward_scaled(past, mask)
        individual = torch.cat([model(p[None], m[None]) for p, m in zip(past, mask)])
    assert prediction.shape == (batch_size, 12, 2)
    assert torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction, scaled * SCALE_METRES)
    torch.testing.assert_close(prediction, individual, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("model_class", [GRUForecaster, TemporalTransformer])
def test_padding_values_have_no_effect(model_class, observations):
    model = model_class().eval()
    past, mask = observations
    corrupt = past.clone()
    corrupt[mask == 0] = float("nan")
    with torch.no_grad():
        torch.testing.assert_close(model(past, mask), model(corrupt, mask))


@pytest.mark.parametrize("model_class", [GRUForecaster, TemporalTransformer])
def test_backward_reaches_weights_and_ignores_padding(model_class, observations):
    torch.manual_seed(0)
    model = model_class().train()
    past, mask = observations
    past.requires_grad_(True)
    # One backward pass checks the interface, without running a training loop.
    prediction = model.forward_scaled(past, mask)
    loss = (prediction - torch.ones_like(prediction)).square().sum(-1).mean()
    loss.backward()
    assert past.grad is not None
    assert torch.isfinite(past.grad).all()
    assert torch.all(past.grad[mask == 0] == 0)
    assert past.grad[mask.bool()].abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_gru_packing_matches_unpadded_recurrence(observations):
    model = GRUForecaster().eval()
    past, mask = observations
    with torch.no_grad():
        embedded = model.embedding(past, mask.bool())
        expected = []
        for row, keep in zip(embedded, mask.bool()):
            _, hidden = model.encoder(row[keep].unsqueeze(0))
            expected.append(model.head(hidden[-1]).reshape(1, 12, 2))
        torch.testing.assert_close(model.forward_scaled(past, mask), torch.cat(expected))


def test_absolute_observation_times_survive_mask_compaction():
    model = GRUForecaster().eval()
    past = torch.zeros(2, 5, 2)
    mask = torch.tensor([[0, 1, 0, 0, 1], [0, 0, 0, 1, 1]], dtype=torch.bool)
    embedded = model.embedding(past, mask)
    # Identical xy at different relative times must have distinct embeddings.
    assert not torch.allclose(embedded[0, 1], embedded[1, 3])
    assert model(past, mask).shape == (2, 12, 2)


@pytest.mark.parametrize("model_class", [GRUForecaster, TemporalTransformer, ConstantVelocity])
@pytest.mark.parametrize("problem", ["mask_shape", "nonbinary", "current_invalid", "nan_valid", "past_shape", "empty"])
def test_invalid_inputs_fail_clearly(model_class, problem, observations):
    past, mask = (a.clone() for a in observations)
    if problem == "mask_shape":
        mask = mask[:, :4]
    elif problem == "nonbinary":
        mask[0, 0] = 0.5
    elif problem == "current_invalid":
        mask[0, -1] = 0
    elif problem == "nan_valid":
        past[0, -1, 0] = float("nan")
    elif problem == "past_shape":
        past = past[:, :4]
    elif problem == "empty":
        past, mask = past[:0], mask[:0]
    with pytest.raises(ValueError):
        model_class()(past, mask, speed_mps=torch.ones(len(past)))


def test_cv_known_speed_and_unavailable_speed(observations):
    past, mask = observations
    speeds = torch.tensor([2., 0., float("nan"), 10.])
    result = ConstantVelocity()(past, mask, speed_mps=speeds)
    assert result.shape == (4, 12, 2)
    assert torch.all(result[:, :, 0] == 0)
    torch.testing.assert_close(result[0, :, 1], torch.arange(1., 13.))
    torch.testing.assert_close(result[3, :, 1], torch.arange(1., 13.) * 5)
    assert torch.all(result[1:3] == 0)


@pytest.mark.parametrize("speed", [None, torch.tensor([-1., 0., 0., 0.]), torch.full((4,), float("inf")), torch.ones(4, 1)])
def test_cv_rejects_missing_or_invalid_speeds(speed, observations):
    with pytest.raises(ValueError):
        ConstantVelocity()(*observations, speed_mps=speed)


def test_speed_lookup_uses_only_reference_tokens():
    calls = []

    class Helper:
        def get_velocity_for_agent(self, instance, sample):
            calls.append((instance, sample))
            return 3.0 if instance == "car" else float("nan")

    speed = speeds_from_helper(Helper(), [{"instance": "car", "sample": "now"}, {"instance": "bus", "sample": "now"}])
    assert calls == [("car", "now"), ("bus", "now")]
    assert speed[0] == 3 and speed[1].isnan()
