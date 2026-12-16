"""Formation temperature, Rw and Archie endpoints of the saturation API.

Checks that the legacy temperature helper always returns degC, that /saturation/rw accepts
formation temperature under both `temp_c` and the legacy `temp_grad` key, and that the
Archie endpoint applies and reports a, m and n.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.saturation import estimate_temperature_gradient


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_legacy_temperature_returns_celsius_for_imperial():
    with pytest.warns(DeprecationWarning):
        t_metric = estimate_temperature_gradient(np.array([2000.0]), "metric")
    assert t_metric[0] == pytest.approx(32.0 + 25.0 * 2.0)
    with pytest.warns(DeprecationWarning):
        t_imp = estimate_temperature_gradient(np.array([2000.0 * 3.28084]), "imperial")
    expected_f = 90.0 + 15.0 * 2000.0 * 3.28084 / 1000.0
    assert t_imp[0] == pytest.approx((expected_f - 32.0) * 5.0 / 9.0)


def test_rw_endpoint_accepts_temp_c_and_legacy_key(client):
    new = client.post(
        "/quick_pp/saturation/rw",
        json={"water_salinity": 35000, "data": [{"temp_c": 90.0}]},
    )
    old = client.post(
        "/quick_pp/saturation/rw",
        json={"water_salinity": 35000, "data": [{"temp_grad": 90.0}]},
    )
    assert new.status_code == 200 and old.status_code == 200
    assert new.json()[0]["RW"] == pytest.approx(old.json()[0]["RW"])


def test_temp_grad_endpoint_returns_celsius(client):
    tg = client.post(
        "/quick_pp/saturation/temp_grad",
        json={"meas_system": "imperial", "data": [{"tvdss": 6561.68}]},
    )
    assert tg.status_code == 200
    row = tg.json()[0]
    assert row["TEMP_C"] == pytest.approx(row["TEMP_GRAD"])
    assert row["TEMP_C"] == pytest.approx((90.0 + 15.0 * 6.56168 - 32.0) * 5.0 / 9.0)


def test_archie_endpoint_uses_and_echoes_a_n(client):
    resp = client.post(
        "/quick_pp/saturation/archie",
        json={
            "data": [
                {"rt": 10.0, "rw": 0.05, "phit": 0.2, "a": 0.81, "m": 2.0, "n": 2.2}
            ]
        },
    )
    assert resp.status_code == 200
    row = resp.json()[0]
    assert row["a"] == 0.81 and row["n"] == 2.2
    assert row["SWT"] == pytest.approx((0.81 * 0.05 / (0.2**2 * 10.0)) ** (1 / 2.2))
