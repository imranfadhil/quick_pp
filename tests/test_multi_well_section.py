"""Tests for the upgraded lean multi-well correlation section endpoint (/well_section & /stick_plot)."""

import numpy as np
import pandas as pd

from quick_pp.app.backend.services.workspace import (
    _SECTION_PRESET_CURVES,
    WorkspaceStickPlotRequest,
    _envelope_downsample_indices,
)


def test_envelope_downsample_preserves_peaks_thin_beds_and_zone_transitions():
    n = 3000
    gr = np.full(n, 60.0, dtype=float)
    # Inject sharp sand streak and hot shale spike
    gr[750] = 12.0
    gr[1850] = 148.0

    zones = np.array(["ZoneA"] * 1000 + ["ZoneB"] * 1000 + ["ZoneC"] * 1000)
    coal_mask = np.zeros(n, dtype=bool)
    coal_mask[1500:1503] = True

    idx = _envelope_downsample_indices(
        n,
        max_pts=400,
        envelope_arrays=[gr],
        zone_values=zones,
        preserve_mask=coal_mask,
    )

    assert len(idx) <= 600
    assert idx[0] == 0
    assert idx[-1] == n - 1
    # Sharp extrema preserved
    assert 750 in idx
    assert 1850 in idx
    # Zone boundaries preserved
    assert 999 in idx and 1000 in idx
    assert 1999 in idx and 2000 in idx
    # Thin coal seam preserved
    assert 1501 in idx


def test_section_preset_curve_sets_are_minimal_and_complete():
    # Geological preset shouldn't pay for SHF/PERM curves
    assert "gr" in _SECTION_PRESET_CURVES["geological"]
    assert "nphi" in _SECTION_PRESET_CURVES["geological"]
    assert "rhob" in _SECTION_PRESET_CURVES["geological"]
    assert "shf" not in _SECTION_PRESET_CURVES["geological"]
    assert "perm" not in _SECTION_PRESET_CURVES["geological"]

    # Reservoir quality preset focuses on porosity, perm, rock flag, net flags
    assert {"phi", "perm", "perm_trans", "rock_flag"}.issubset(
        _SECTION_PRESET_CURVES["reservoir"]
    )
    assert "shf" not in _SECTION_PRESET_CURVES["reservoir"]

    # Fluid preset includes RT, BVO, SHF, contacts/flags
    assert {"gr", "rt", "phi", "sw", "shf", "bvo", "bvoh"}.issubset(
        _SECTION_PRESET_CURVES["fluid"]
    )

    # QAQC preset only requests raw/norm + badhole + GR
    assert _SECTION_PRESET_CURVES["qaqc"] == {"gr", "qaqc_raw", "qaqc_norm", "badhole"}


def test_stick_plot_request_defaults_are_lean_and_backward_compatible():
    req = WorkspaceStickPlotRequest()
    assert req.max_points_per_well == 1200
    assert req.preset == "fluid"
    assert req.include_md_only is False
    assert req.include_markers is True
    assert req.well_names is None


def test_workspace_well_section_honors_ssot_basis_projection_and_md_only(monkeypatch):
    from quick_pp.app.backend.services import workspace as ws

    n = 40
    depths = np.linspace(2000.0, 2039.0, n)
    df_tvd = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVDSS": depths - 20.0,
            "ZONES": ["ZoneA"] * 20 + ["ZoneB"] * 20,
            "GR": np.linspace(30.0, 110.0, n),
            "PHIT": np.full(n, 0.24),
            "PHIE": np.full(n, 0.18),
            "SWT": np.full(n, 0.40),
            "SWE": np.full(n, 0.20),
            "RT": np.full(n, 25.0),
            "PERM": np.full(n, 150.0),
            "PERM_TRANS": np.full(n, 180.0),
            "ROCK_FLAG": np.full(n, 3),
        }
    )
    df_md_only = df_tvd.drop(columns=["TVDSS"]).copy()

    monkeypatch.setattr(
        ws,
        "get_project_summary",
        lambda pid: {"wells": [{"name": "W-TVD"}, {"name": "W-MD"}]},
    )
    monkeypatch.setattr(ws, "get_project_poro_sat_basis", lambda pid: "effective")
    monkeypatch.setattr(
        ws,
        "_get_merged_dataframe_sync",
        lambda pid, wn: df_tvd.copy() if wn == "W-TVD" else df_md_only.copy(),
    )

    class _DummyCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ws, "get_db", lambda: _DummyCtx())

    # 1. Effective basis + fluid preset + include_md_only=True
    res_fluid = ws.workspace_stick_plot(
        1,
        WorkspaceStickPlotRequest(
            preset="fluid",
            include_md_only=True,
            max_points_per_well=500,
        ),
    )
    assert res_fluid["basis"] == "effective"
    assert res_fluid["phi_curve"] == "PHIE"
    assert res_fluid["sw_curve"] == "SWE"
    assert res_fluid["skipped_no_tvd_wells"] == ["W-MD"]
    assert len(res_fluid["wells"]) == 2

    w_tvd = next(w for w in res_fluid["wells"] if w["well_name"] == "W-TVD")
    w_md = next(w for w in res_fluid["wells"] if w["well_name"] == "W-MD")
    assert w_tvd["has_tvd"] is True
    assert w_md["has_tvd"] is False
    assert all(v is None for v in w_md["tvd"])  # MD is never silently equated to TVDSS!
    assert abs(w_tvd["phi"][0] - 0.18) < 1e-4
    assert abs(w_tvd["sw"][0] - 0.20) < 1e-4
    # Basis-conserved HCPV: PHIE*(1-SWE) == 0.18 * 0.80 == 0.144
    assert abs(w_tvd["bvo"][0] - 0.144) < 1e-4
    # Fluid preset omits PERM / ROCK_FLAG for lean payloads
    assert "perm" not in w_tvd
    assert "rock_flag" not in w_tvd
    assert "rt" in w_tvd

    # 2. Reservoir quality preset requests only W-TVD and includes PERM_TRANS & ROCK_FLAG
    res_rq = ws.workspace_stick_plot(
        1,
        WorkspaceStickPlotRequest(
            well_names=["W-TVD"],
            preset="reservoir",
            include_md_only=False,
        ),
    )
    assert len(res_rq["wells"]) == 1
    w_rq = res_rq["wells"][0]
    assert "perm_trans" in w_rq
    assert "rock_flag" in w_rq
    assert "shf" not in w_rq
    assert "rt" not in w_rq


def test_multi_curve_envelope_preserves_secondary_rhob_nphi_spikes():
    n = 3000
    gr = np.full(n, 60.0, dtype=float)  # flat GR
    rhob = np.full(n, 2.45, dtype=float)
    nphi = np.full(n, 0.20, dtype=float)
    # Sharp gas-crossover spike on RHOB and NPHI only
    rhob[1234] = 1.98
    nphi[2100] = 0.04

    idx = _envelope_downsample_indices(
        n,
        max_pts=600,
        envelope_arrays=[gr, rhob, nphi],
    )
    assert 1234 in idx
    assert 2100 in idx


def test_per_well_windows_returns_native_resolution_and_preserves_full_bounds(
    monkeypatch,
):
    from quick_pp.app.backend.services import workspace as ws

    n = 4000
    depths = np.linspace(1000.0, 3000.0, n)  # 0.5m step
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVDSS": depths,
            "ZONES": ["Overburden"] * 1500 + ["Brent"] * 500 + ["Underburden"] * 2000,
            "GR": np.linspace(20.0, 120.0, n),
            "RHOB": np.full(n, 2.35),
            "NPHI": np.full(n, 0.22),
        }
    )

    monkeypatch.setattr(
        ws, "get_project_summary", lambda pid: {"wells": [{"name": "2-5-3"}]}
    )
    monkeypatch.setattr(ws, "get_project_poro_sat_basis", lambda pid: "total")
    monkeypatch.setattr(ws, "_get_merged_dataframe_sync", lambda pid, wn: df.copy())

    class _DummyCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ws, "get_db", lambda: _DummyCtx())

    # Tier 1 overview: downsampled
    t1 = ws.workspace_stick_plot(
        1,
        WorkspaceStickPlotRequest(preset="geological", max_points_per_well=800),
    )
    w1 = t1["wells"][0]
    assert w1["is_downsampled"] is True
    assert w1["raw_row_count"] == 4000
    assert w1["returned_row_count"] < 1200

    # Tier 2 windowed slice on Brent [1750, 2000] (~500 rows) -> 100% native!
    t2 = ws.workspace_stick_plot(
        1,
        WorkspaceStickPlotRequest(
            well_names=["2-5-3"],
            preset="geological",
            per_well_windows={"2-5-3": [1750.0, 2000.0]},
            window_axis="tvd",
            max_points_per_well=2000,
        ),
    )
    w2 = t2["wells"][0]
    assert w2["is_downsampled"] is False
    assert w2["raw_row_count"] == w2["returned_row_count"]
    assert 490 <= w2["returned_row_count"] <= 510
    # Full-well bounds preserved
    assert w2["min_tvd"] == 1000.0
    assert w2["max_tvd"] == 3000.0
