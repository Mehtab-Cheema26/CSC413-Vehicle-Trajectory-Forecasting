import pytest
import torch

from trajectory_forecasting.evaluation import average_displacement_error, final_displacement_error
from trajectory_forecasting.training.trainer import ade as trainer_ade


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
