import pytest
import torch

from trajectory_forecasting.evaluation import average_displacement_error, final_displacement_error
from trajectory_forecasting.evaluation.metrics import displacement_errors
from trajectory_forecasting.training.trainer import ade as trainer_ade


def test_displacement_errors_per_example_and_step_in_metres():
    target = torch.tensor([
        [[1., 2.], [2., -1.], [-3., 4.]],
        [[0., 1.], [-2., -3.], [3., 2.]],
    ])
    prediction = torch.tensor([
        [[1., 2.], [-1., 3.], [-3., -2.]],
        [[6., -7.], [-2., -2.], [8., -10.]],
    ])
    expected = torch.tensor([[0., 5., 6.], [10., 1., 13.]])
    torch.testing.assert_close(displacement_errors(prediction, target), expected)


def test_known_trajectories_in_metres():
    target = torch.zeros(2, 3, 2)
    prediction = torch.tensor([
        [[0., 0.], [3., 4.], [6., 8.]],
        [[-3., -4.], [0., 0.], [0., 0.]],
    ])
    torch.testing.assert_close(average_displacement_error(prediction, target), torch.tensor(20. / 6.))
    torch.testing.assert_close(final_displacement_error(prediction, target), torch.tensor(5.))
    torch.testing.assert_close(trainer_ade(prediction, target), average_displacement_error(prediction, target))
    assert average_displacement_error(target, target) == 0
    assert final_displacement_error(target, target) == 0


@pytest.mark.parametrize("bad", [torch.zeros(2, 2, 2), torch.zeros(2, 3), torch.full((2, 3, 2), float("nan"))])
def test_rejects_invalid_predictions(bad):
    target = torch.zeros(2, 3, 2)
    for metric in (average_displacement_error, final_displacement_error):
        with pytest.raises(ValueError):
            metric(bad, target)
