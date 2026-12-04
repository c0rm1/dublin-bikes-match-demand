import numpy as np

from bikes.data import km


def test_haversine_like_distance():
    # Aviva Stadium to Croke Park is about 3 km
    assert 2.5 < km(53.3352, -6.2285, 53.3607, -6.2512) < 3.5
    assert km(53.0, -6.0, 53.0, -6.0) == 0
