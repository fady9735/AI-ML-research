import numpy as np
import pytest

from airfoil_ml.geometry import Airfoil, coordinates, section_area


def test_symmetric_geometry_and_thickness():
    shape = Airfoil(0, .4, .12)
    xy = coordinates(shape)
    assert xy.shape == (201, 2)
    np.testing.assert_allclose(xy[:101, 0], xy[100:, 0][::-1])
    np.testing.assert_allclose(xy[:101, 1], -xy[100:, 1][::-1])
    assert np.max(xy[:, 1]) * 2 == pytest.approx(.12, abs=.0002)
    assert section_area(shape) == pytest.approx(.0822, abs=.0003)
    np.testing.assert_allclose(xy[100], [0, 0])
    assert xy[0, 1] > 0 > xy[-1, 1]  # finite trailing edge


def test_symmetric_shapes_share_identity():
    assert Airfoil(0, .2, .12).geometry_id == Airfoil(0., .7, .12).geometry_id


@pytest.mark.parametrize("parameters", [(float("nan"), .4, .12), (.2, .4, .12), (.02, 0, .12)])
def test_invalid_geometry(parameters):
    with pytest.raises(ValueError):
        Airfoil(*parameters)
