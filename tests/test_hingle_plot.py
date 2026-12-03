import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from quick_pp.saturation import hingle_plot, pickett_plot, rt_phit_xplot


def _make_archie_data(a=1.0, m=2.0, n=2.0, rw=0.05):
    phi = np.linspace(0.05, 0.35, 40)
    sw = np.full_like(phi, 1.0)
    rt = (a * rw) / (np.power(phi, m) * np.power(sw, n))
    rhob = 2.65 - phi * (2.65 - 1.0)
    dtc = 55.5 + phi * (189.0 - 55.5)
    return rt, phi, rhob, dtc


def test_hingle_plot_phit_linear_archie_rays():
    rt, phi, _, _ = _make_archie_data(a=1.0, m=2.0, n=2.0, rw=0.05)
    fig = hingle_plot(rt, phi, a=1.0, m=2.0, n=2.0, rw=0.05, poro_type="PHIT")
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() == "linear"
        assert ax.get_yscale() == "linear"
        # First plotted line should be Sw=100% ray starting at (0, 0)
        ro_line = ax.lines[0]
        xdata, ydata = ro_line.get_xdata(), ro_line.get_ydata()
        assert np.isclose(xdata[0], 0.0)
        assert np.isclose(ydata[0], 0.0)
        # Verify Archie relation at endpoint: x = (1/(a*rw))^(1/m) * phi
        expected_x = (1.0 / (1.0 * 0.05)) ** (1.0 / 2.0) * ydata[1]
        assert np.isclose(xdata[1], expected_x)
        # First x tick should be infinity at x=0
        assert ax.get_xticklabels()[0].get_text() == "∞"
    finally:
        plt.close(fig)


def test_hingle_plot_rhob_inverts_y_and_intercepts_rho_ma():
    rt, _, rhob, _ = _make_archie_data(a=1.0, m=2.0, n=2.0, rw=0.04)
    fig = hingle_plot(
        rt,
        rhob,
        a=1.0,
        m=2.0,
        n=2.0,
        rw=0.04,
        poro_type="RHOB",
        matrix_val=2.65,
        fluid_val=1.0,
    )
    try:
        ax = fig.axes[0]
        # Porosity increases upward -> RHOB axis must be inverted (ylim[0] > ylim[1])
        ymin, ymax = ax.get_ylim()
        assert ymin > ymax
        ro_line = ax.lines[0]
        assert np.isclose(ro_line.get_xdata()[0], 0.0)
        assert np.isclose(ro_line.get_ydata()[0], 2.65)
    finally:
        plt.close(fig)


def test_hingle_plot_dtc_intercepts_dt_ma():
    rt, _, _, dtc = _make_archie_data(a=1.0, m=1.8, n=2.0, rw=0.08)
    fig = hingle_plot(
        rt,
        dtc,
        a=1.0,
        m=1.8,
        n=2.0,
        rw=0.08,
        poro_type="DTC",
        matrix_val=55.5,
        fluid_val=189.0,
        color=np.linspace(0.0, 0.5, len(rt)),
    )
    try:
        ax = fig.axes[0]
        ymin, ymax = ax.get_ylim()
        assert ymin < ymax
        ro_line = ax.lines[0]
        assert np.isclose(ro_line.get_xdata()[0], 0.0)
        assert np.isclose(ro_line.get_ydata()[0], 55.5)
    finally:
        plt.close(fig)


def test_hingle_plot_validation():
    rt, phi, _, _ = _make_archie_data()
    with pytest.raises(ValueError, match="strictly positive"):
        hingle_plot(rt, phi, m=-2.0)
    with pytest.raises(ValueError, match="Unsupported poro_type"):
        hingle_plot(rt, phi, poro_type="GR")
    with pytest.raises(ValueError, match="distinct"):
        hingle_plot(rt, phi, poro_type="RHOB", matrix_val=2.65, fluid_val=2.65)


def test_rt_phit_xplot_and_pickett_plot_return_figures_without_div0():
    rt, phi, _, _ = _make_archie_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig1 = rt_phit_xplot(rt, phi, m=2.0, rw=0.05)
        fig2 = pickett_plot(rt, phi, m=2.0, min_rw=0.05)
    try:
        assert isinstance(fig1, matplotlib.figure.Figure)
        assert isinstance(fig2, matplotlib.figure.Figure)
        assert fig1.axes[0].get_xscale() == "log"
        assert fig2.axes[0].get_xscale() == "log"
    finally:
        plt.close(fig1)
        plt.close(fig2)
