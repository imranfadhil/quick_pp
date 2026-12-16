"""Tests for subsurface petrophysics, rock physics, geomechanics, TOC,
upscaling HCPV conservation, DST relative-permeability coupling, and
stratigraphic geostatistics safeguards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quick_pp.borehole_corrections import apply_environmental_corrections
from quick_pp.conditioning import (
    ToolResolutionSpec,
    check_conductivity_conservation,
    harmonize_nuclear_logs,
)
from quick_pp.dst_calibration import compare_test_group, interval_kh_log
from quick_pp.geostatistics import (
    compute_stratigraphic_normalized_depth,
    fit_vertical_variogram,
)
from quick_pp.lithology.multi_mineral import MultiMineral
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.qaqc import (
    PROVENANCE_MEASURED,
    PROVENANCE_NULL,
    PROVENANCE_RECON_OOD_CLAMPED,
    PROVENANCE_RECONSTRUCTED,
    build_reconstruction_provenance,
    reconstruct_badhole_rhob,
)
from quick_pp.rock_physics.geomechanics import estimate_overburden_pressure
from quick_pp.rock_physics.rpm import (
    gassmann_fluid_substitution,
    slowness_to_velocity_m_s,
)
from quick_pp.source_rock import estimate_toc_passey, passey_delta_log_r
from quick_pp.upscaling import upscale_logs, verify_hcpv_conservation


def test_badhole_reconstruction_provenance_and_ood_bounds_clamping():
    raw = np.array([2.35, 2.38, np.nan, 1.50, 2.40])
    recon = np.array(
        [2.35, 2.38, 0.70, 3.60, 2.40]
    )  # OOD predictions outside [1.0, 3.2]
    rflag = np.array([0.0, 0.0, 1.0, 1.0, 0.0])

    out = build_reconstruction_provenance(
        raw, recon, rflag, curve_name="RHOB", good_hole_rmse=0.04
    )
    assert out["physical_clamped_count"] == 2
    assert np.isclose(out["curve_clamped"][2], 1.0)
    assert np.isclose(out["curve_clamped"][3], 3.2)
    assert out["provenance_mask"][0] == PROVENANCE_MEASURED
    assert out["provenance_mask"][2] == PROVENANCE_RECON_OOD_CLAMPED
    assert out["provenance_mask"][3] == PROVENANCE_RECON_OOD_CLAMPED
    assert out["recon_uncertainty"][2] == pytest.approx(0.08)
    assert out["recon_uncertainty"][0] < out["recon_uncertainty"][2]

    # End-to-end reconstruct_badhole_rhob emits provenance mask & uncertainty in summary
    n = 120
    depth = np.linspace(2000.0, 2018.0, n)
    gr = np.linspace(25.0, 95.0, n)
    nphi = 0.12 + 0.002 * gr
    dtc = 65.0 + 0.35 * gr
    rhob = 2.60 - 0.004 * gr
    badhole = np.zeros(n, dtype=float)
    badhole[50:65] = 1.0
    rhob[50:65] = 1.65  # severe washout artifact

    rhob_c, _syn, r_flag, summary = reconstruct_badhole_rhob(
        rhob=rhob,
        badhole_mask=badhole,
        nphi=nphi,
        dtc=dtc,
        gr=gr,
        depth=depth,
        method="multivariate",
    )
    assert "RHOB_PROVENANCE_MASK" in summary
    assert "RHOB_RECON_UNCERTAINTY" in summary
    assert len(summary["RHOB_PROVENANCE_MASK"]) == n
    assert np.all(rhob_c[r_flag > 0.5] >= 1.0)
    assert np.all(rhob_c[r_flag > 0.5] <= 3.2)
    assert np.any(summary["RHOB_PROVENANCE_MASK"] == PROVENANCE_RECONSTRUCTED)
    assert PROVENANCE_NULL == 0


def test_conditioning_conductivity_conservation_and_nonuniform_guard():
    rt_raw = np.array([2.0, 5.0, 20.0, 10.0, 2.0])
    rt_good = rt_raw * 1.01
    rt_bad = rt_raw * 1.50
    qc_ok = check_conductivity_conservation(rt_raw, rt_good, tol_pct=5.0)
    qc_fail = check_conductivity_conservation(rt_raw, rt_bad, tol_pct=5.0)
    assert qc_ok["conserved"] is True
    assert qc_fail["conserved"] is False
    assert qc_fail["rel_error_pct"] > 20.0

    # Non-uniform depth grid rejected when resample_nonuniform=False
    df_nonunif = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1000.15, 1000.30, 1001.20, 1001.35],
            "GR": [40.0, 45.0, 55.0, 60.0, 50.0],
        }
    )
    with pytest.raises(ValueError, match="uniformly sampled"):
        harmonize_nuclear_logs(df_nonunif, curves=["GR"], resample_nonuniform=False)

    # Resistivity deconvolution emits conductivity conservation warning if drift > 5%
    z = np.arange(0.0, 15.0, 0.1524)
    rt = np.where((z > 5.0) & (z < 7.0), 50.0, 2.0)
    df_rt = pd.DataFrame({"DEPTH": z, "RT": rt})
    spec_rt = ToolResolutionSpec(
        curve_name="RT",
        fwhm_m=1.2,
        lower_bound=0.2,
        upper_bound=2000.0,
        noise_floor=0.1,
        vrf_type="gaussian",
    )
    res = harmonize_nuclear_logs(
        df_rt, specs={"RT": spec_rt}, curves=["RT"], check_alignment=False
    )
    assert "RT_ENH" in res.df.columns


def test_borehole_corrections_flags_heavy_mud_weight_barite_pef():
    n = 30
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2500.0, 2504.5, n),
            "GR": np.full(n, 55.0),
            "RHOB": np.full(n, 2.35),
            "NPHI": np.full(n, 0.22),
            "PEF": np.full(n, 3.2),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
        }
    )
    out_df = apply_environmental_corrections(df, mud_weight=14.5)
    assert "PEF_ENV_CORR" in out_df.columns
    assert out_df["PEF_ENV_CORR"].isna().all()
    assert any(
        "12.0 ppg" in note and "PEF" in note
        for note in out_df.attrs.get("env_assumptions", [])
    )


def test_multi_mineral_emits_synth_curves_incoherence_and_dof_diagnostics():
    n = 15
    gr = np.linspace(20.0, 90.0, n)
    rhob = np.linspace(2.25, 2.55, n)
    nphi = np.linspace(0.24, 0.30, n)
    pef = np.linspace(2.0, 3.5, n)
    mm = MultiMineral(minerals=["QUARTZ", "SHALE", "CALCITE"], fluids=["WATER"])
    out = mm.estimate_lithology(gr=gr, rhob=rhob, nphi=nphi, pef=pef)

    for col in (
        "GR_SYNTH",
        "RHOB_SYNTH",
        "NPHI_SYNTH",
        "PEF_SYNTH",
        "SOLVER_INCOHERENCE",
        "SOLVER_DOF",
    ):
        assert col in out.columns
    assert np.all(np.isfinite(out["SOLVER_INCOHERENCE"]))
    assert "matrix_rank" in mm.last_diagnostics
    assert "condition_number" in mm.last_diagnostics
    assert mm.last_diagnostics["matrix_rank"] >= 3


def test_thin_beds_vertex_validation_oob_projection_and_laminar_singularity():
    # Degenerate endpoints raise ValueError
    with pytest.raises(ValueError, match="Degenerate Thomas-Stieber"):
        ThinBeds(dry_sand_poro=0.0, dry_shale_poro=0.1)
    with pytest.raises(ValueError, match="Degenerate Thomas-Stieber"):
        ThinBeds(dry_sand_poro=1.0, dry_shale_poro=0.1)

    tb = ThinBeds(dry_sand_poro=0.32, dry_shale_poro=0.10)
    # Include an inside point, an OOB point (negative porosity / extreme vsh), and a pure shale point
    phit = np.array([0.21, 0.48, 0.10])
    vsh = np.array([0.50, 0.90, 0.995])
    vlam, vdis, _vsd, phi_sd, vstr, _, _phie = tb.litho_poro_fraction(phit, vsh)
    assert tb.last_lrlc_oob_flag is not None
    assert tb.last_lrlc_oob_flag[0] == 0
    assert tb.last_lrlc_oob_flag[1] == 1  # out-of-simplex flagged & projected
    assert tb.last_laminar_singularity_flag[2] == 1  # 1 - Vlam < 0.02 guarded
    assert np.all(np.isfinite(phi_sd))
    assert np.allclose(vlam[0] + vdis[0] + vstr[0], 0.50, atol=1e-6)

    # Singularity guard in intrinsic_sand_resistivity_and_sw:
    # For Vlam=0.40, Rsh=2.0, true Rt_sand=25.0 -> bulk Rt = 1/(0.40/2.0 + 0.60/25.0) = 4.4643 ohm.m
    res_sw = tb.intrinsic_sand_resistivity_and_sw(
        rt=np.array([4.4642857, 2.0]),
        vsh_lam=np.array([0.40, 0.99]),
        rshale=2.0,
        phit_sand=np.array([0.28, 0.28]),
        rw=0.05,
    )
    assert res_sw["LAMINAR_SINGULARITY_FLAG"][0] == 0
    assert res_sw["LAMINAR_SINGULARITY_FLAG"][1] == 1
    assert np.isclose(res_sw["RT_SAND"][0], 25.0, rtol=1e-4)
    assert np.isnan(res_sw["RT_SAND"][1]) and np.isnan(res_sw["SW_SAND"][1])


def test_gassmann_vrh_bounds_and_canonical_sonic_units():
    # Canonical us/m vs us/ft equivalence
    v_imp = slowness_to_velocity_m_s(np.array([76.2]), unit="us/ft")
    v_met = slowness_to_velocity_m_s(np.array([250.0]), unit="us/m")
    assert np.isclose(v_imp[0], 4000.0, rtol=1e-4)
    assert np.isclose(v_met[0], 4000.0, rtol=1e-4)

    # Sample 0: physically valid brine-saturated quartz sandstone -> gas substitution lowers Vp
    # Sample 1: cycle-skipped unphysical Vp (exceeds Voigt bound) -> flagged & NaN
    out = gassmann_fluid_substitution(
        vp=np.array([3600.0, 7500.0]),
        vs=np.array([2100.0, 2100.0]),
        rhob=np.array([2.32, 2.32]),
        phi=np.array([0.20, 0.20]),
        k_mineral_gpa=37.0,
        k_fluid_in_gpa=2.5,
        rho_fluid_in_gcc=1.03,
        k_fluid_out_gpa=0.08,
        rho_fluid_out_gcc=0.20,
    )
    assert out["VRH_VIOLATION_FLAG"][0] == 0
    assert out["VRH_VIOLATION_FLAG"][1] == 1
    assert np.isfinite(out["VP_OUT"][0]) and out["VP_OUT"][0] < 3600.0
    assert 0.0 <= out["POISSON_OUT"][0] < 0.5
    assert np.isnan(out["VP_OUT"][1]) and np.isnan(out["K_SAT_OUT"][1])


def test_geomechanics_offshore_mudline_and_amoco_shallow_compaction():
    tvd_kb = np.linspace(1500.0, 2500.0, 50)
    rhob = np.full_like(tvd_kb, 2.35)
    sv_const = estimate_overburden_pressure(
        rhob,
        tvd_kb,
        water_depth_m=500.0,
        air_gap_m=25.0,
        tvd_reference="kb",
        shallow_density_profile="constant",
    )
    sv_amoco = estimate_overburden_pressure(
        rhob,
        tvd_kb,
        water_depth_m=500.0,
        air_gap_m=25.0,
        tvd_reference="kb",
        shallow_density_profile="amoco",
        mudline_rhob=1.95,
    )
    # Amoco shallow compaction uses lower near-seabed density (1.95 -> 2.35), so Sv_amoco < Sv_const
    assert np.all(np.isfinite(sv_amoco))
    assert sv_amoco[0] < sv_const[0]
    assert sv_amoco[-1] > sv_amoco[0]


def test_source_rock_passey_unit_guards_and_lom_clamping():
    # Metric us/m converted identically to canonical us/ft
    dlogr_imp = passey_delta_log_r(
        50.0,
        95.0,
        r_baseline=5.0,
        poro_baseline=75.0,
        porosity_type="sonic",
        porosity_unit="us/ft",
    )
    dlogr_met = passey_delta_log_r(
        50.0,
        95.0 / 0.3048,
        r_baseline=5.0,
        poro_baseline=75.0 / 0.3048,
        porosity_type="sonic",
        porosity_unit="us/m",
    )
    assert np.isclose(dlogr_imp, dlogr_met, rtol=1e-6)

    # Unannotated metric us/m sonic raises ValueError instead of blowing up TOC 3.28x
    with pytest.raises(ValueError, match="metric us/m"):
        passey_delta_log_r(
            50.0,
            np.array([310.0, 320.0]),
            r_baseline=5.0,
            poro_baseline=250.0,
            porosity_type="sonic",
        )

    # Neutron % converted identically to v/v
    d_vv = passey_delta_log_r(
        30.0,
        0.35,
        r_baseline=3.0,
        poro_baseline=0.25,
        porosity_type="neutron",
        porosity_unit="v/v",
    )
    d_pct = passey_delta_log_r(
        30.0,
        35.0,
        r_baseline=3.0,
        poro_baseline=25.0,
        porosity_type="neutron",
        porosity_unit="%",
    )
    assert np.isclose(d_vv, d_pct, rtol=1e-6)

    # LOM clamped to [6, 18]
    toc_low = estimate_toc_passey(1.0, lom=2.0)
    toc_6 = estimate_toc_passey(1.0, lom=6.0)
    assert np.isclose(toc_low, toc_6)


def test_upscaling_hcpv_conservation_and_averaging_domain():
    z = np.arange(2000.0, 2010.0, 0.25)
    df = pd.DataFrame(
        {
            "DEPTH": z,
            "VSHALE": np.where(z < 2005.0, 0.10, 0.65),
            "PHIT": np.where(z < 2005.0, 0.24, 0.08),
            "SWT": np.where(z < 2005.0, 0.20, 0.90),
            "PERM": np.where(z < 2005.0, 150.0, 0.05),
        }
    )
    up_gross = upscale_logs(df, cell_size=2.0, net_only=False)
    assert up_gross.attrs["averaging_domain"] == "gross_interval"
    assert (up_gross["AVERAGING_DOMAIN"] == "gross_interval").all()
    assert up_gross.attrs["hcpv_conservation"]["conserved"] is True
    assert up_gross.attrs["hcpv_conservation"]["rel_error"] < 1e-6

    up_net = upscale_logs(
        df,
        cell_size=2.0,
        net_only=True,
        cutoffs={"VSHALE": 0.4, "PHIT": 0.1, "SWT": 0.7},
    )
    assert up_net.attrs["averaging_domain"] == "net_only"
    assert up_net.attrs["hcpv_conservation"]["conserved"] is True
    qc_check = verify_hcpv_conservation(df, up_gross)
    assert qc_check["conserved"] is True


def test_dst_kr_coupling_and_stratigraphic_variogram_guard():
    depth = np.arange(2000.0, 2010.0, 0.5)
    perm = np.full_like(depth, 100.0)
    kr = np.full_like(depth, 0.4)

    res_abs = interval_kh_log(depth, perm, 2000.0, 2009.5)
    res_eff = interval_kh_log(depth, perm, 2000.0, 2009.5, kr_curve=kr)
    assert res_eff["kh_basis"] == "effective_kr"
    assert np.isclose(res_eff["kh_log_gross"], 0.4 * res_abs["kh_log_gross"], rtol=1e-6)

    # Without kr_curve, a transition-zone DST with kh = 0.4 * kh_abs triggers warning
    perf = [
        {
            "name": "DST-1",
            "top": 2000.0,
            "bottom": 2009.5,
            "kh_reported": res_eff["kh_log_gross"],
        }
    ]
    cmp_no_kr = compare_test_group(perf, depth, perm, net_mask=None)
    assert any("relative permeability" in w for w in cmp_no_kr["warnings"])

    cmp_with_kr = compare_test_group(perf, depth, perm, net_mask=None, kr_curve=kr)
    assert np.isclose(cmp_with_kr["ratio"], 1.0, rtol=1e-4)

    # Stratigraphic normalized depth and multi-well variogram guard
    z_norm = compute_stratigraphic_normalized_depth(
        np.array([2000.0, 2050.0, 2100.0]), 2000.0, 2100.0
    )
    assert np.allclose(z_norm, [0.0, 0.5, 1.0])

    rng = np.random.default_rng(7)
    s1 = (np.linspace(0.0, 1.0, 40), rng.normal(size=40))
    s2 = (np.linspace(0.0, 1.0, 40), rng.normal(size=40))
    with pytest.raises(ValueError, match="Z_STRAT_NORM"):
        fit_vertical_variogram(
            [s1, s2], depth_frame="md", require_stratigraphic_for_multiwell=True
        )
    vg_ok = fit_vertical_variogram([s1, s2], depth_frame="stratigraphic_norm")
    assert vg_ok["depth_frame"] == "stratigraphic_norm"
