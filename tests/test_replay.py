import numpy as np
import pytest

from claimvariance.allocation import Design
from claimvariance.replay import Gaps, replay


def test_disjoint_replay():
    x = np.zeros((4, 2, 6, 2))
    x[0, 0, 0, 0] = 1
    x[:, 1, 3:] = 0.25
    h = np.zeros((4, 2))
    h[-1, 0] = 1
    assert replay(x, h, Design(2, 1, 1)) == Gaps(0.5, -0.25, 0.25)
    assert replay(x.mean(-1), h, Design(2, 1, 1, "probability")) == Gaps(0.25, -0.25, 0.25)


@pytest.mark.parametrize(
    "design",
    [Design(5, 1, 1), Design(2, 3, 1), Design(1, 1, 3), Design(1, 1, 1, "probability")],
)
def test_reject_infeasible_replay(design):
    with pytest.raises(ValueError):
        replay(np.ones((4, 2, 4, 2)), np.zeros((4, 2)), design)
