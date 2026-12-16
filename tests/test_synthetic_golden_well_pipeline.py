"""Tier 2 End-to-End Verification on the 7-Zone Synthetic Golden Benchmark Well.

Runs the complete petrophysical workflow from raw LAS 2.0 text ingest through
5-stage LAS hygiene, canonical UoM normalization, borehole/barite corrections,
badhole density reconstruction, lithology/porosity/saturation/permeability,
gap-capped reservoir summary, HCPV-conserving log upscaling, and Eclipse SWOF
ASCII compiler gate validation.
"""

from __future__ import annotations

import io

import lasio
import numpy as np
import pandas as pd

from quick_pp.borehole_corrections import apply_environmental_corrections
from quick_pp.deliverables.validators import validate_simulator_deck_ascii
from quick_pp.las_handler import apply_las_ingestion_hygiene, standardize_curve_units
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.permeability import timur_permeability
from quick_pp.porosity import density_porosity, effective_porosity
from quick_pp.qaqc import (
    PROVENANCE_RECONSTRUCTED,
    badhole_flagging,
    reconstruct_badhole_rhob,
)
from quick_pp.ressum import calc_reservoir_summary
from quick_pp.saturation import archie_saturation, waxman_smits_saturation
from quick_pp.scal import generate_swof_table
from quick_pp.synthetic_benchmark import generate_seven_zone_golden_well
from quick_pp.upscaling import upscale_logs, verify_hcpv_conservation


def _assign_golden_zones(depths: np.ndarray) -> np.ndarray:
    labels = np.empty(len(depths), dtype=object)
    for i, d in enumerate(depths):
        if d < 2020.0:
            labels[i] = "CLEAN_WET_SAND"
        elif d < 2040.0:
            labels[i] = "LIGHT_OIL_SAND"
        elif d < 2055.0:
            labels[i] = "GAS_CROSSOVER_SAND"
        elif d < 2075.0:
            labels[i] = "LAMINATED_THIN_BED"
        elif d < 2085.0:
            labels[i] = "TIGHT_ANHYDRITE"
        elif d < 2100.0:
            labels[i] = "BARITE_WASHOUT"
        else:
            labels[i] = "UNLOGGED_SPLICE_GAP"
    return labels


def test_seven_zone_synthetic_golden_well_end_to_end_pipeline():
    bundle = generate_seven_zone_golden_well()
    gt = bundle.ground_truth

    # 1. Raw LAS 2.0 parse -> 5-stage LAS ingestion hygiene -> Energistics UoM standardization
    las = lasio.read(io.StringIO(bundle.las_text))
    raw_df = las.df().reset_index()
    unit_map = {c.mnemonic.upper(): (c.unit or "") for c in las.curves}

    hyg_df, hyg_report = apply_las_ingestion_hygiene(
        raw_df, depth_col="DEPTH", header_null=-999.25
    )
    # Duplicate casing-shoe splice depth at 2120.0 m removed; -999.25 sentinels swept to NaN
    assert hyg_report["duplicate_depths_collapsed"] == 1
    assert hyg_report["gap_count"] == 1
    assert hyg_df["DEPTH"].is_monotonic_increasing
    assert not (hyg_df["RHOB"] == -999.25).any()
    assert hyg_df["DZ_CELL"].max() <= 1.5 * bundle.depth_step_m + 1e-9

    std_df, _std_units, _conversions = standardize_curve_units(
        hyg_df, unit_map, strict_units=True
    )
    std_df["ZONES"] = _assign_golden_zones(std_df["DEPTH"].to_numpy(dtype=float))
    std_df["WELL_NAME"] = "GOLDEN-7ZONE-001"

    # 2. Environmental corrections & barite mud PEF guard (Zone 6)
    env_df = apply_environmental_corrections(
        std_df, mud_weight=bundle.mud_weight_ppg, depth_unit="m"
    )
    assert env_df["PEF_ENV_CORR"].isna().all()
    assert any("12.0 ppg" in n for n in env_df.attrs.get("env_assumptions", []))

    # 3. Badhole flagging & RHOB reconstruction with provenance mask + uncertainty (Zone 6)
    bh_df = badhole_flagging(std_df.copy())
    bh_mask = pd.to_numeric(bh_df["BADHOLE"], errors="coerce").fillna(0).to_numpy()
    z6_mask = std_df["ZONES"] == "BARITE_WASHOUT"
    assert bh_mask[z6_mask].mean() >= 0.90

    rhob_corr, _syn, r_flag, recon_summary = reconstruct_badhole_rhob(
        rhob=std_df["RHOB"].to_numpy(dtype=float),
        badhole_mask=bh_mask,
        dtc=std_df["DTC"].to_numpy(dtype=float),
        gr=std_df["GR"].to_numpy(dtype=float),
        depth=std_df["DEPTH"].to_numpy(dtype=float),
        method="multivariate",
    )
    assert "RHOB_PROVENANCE_MASK" in recon_summary
    assert "RHOB_RECON_UNCERTAINTY" in recon_summary
    assert r_flag[z6_mask].mean() >= 0.90
    # Reconstructed density in Zone 6 washout recovers from 1.75 g/cc toward matrix+fluid (> 2.15 g/cc)
    assert np.nanmean(rhob_corr[z6_mask]) > 2.15
    assert np.any(
        recon_summary["RHOB_PROVENANCE_MASK"][z6_mask] == PROVENANCE_RECONSTRUCTED
    )

    # 4. Deterministic CPI: Vsh, Porosity, Saturation (Archie + Waxman-Smits), Thomas-Stieber, Perm
    vsh = np.clip((std_df["GR"].to_numpy(dtype=float) - 20.0) / 100.0, 0.0, 1.0)
    phid = np.clip(
        density_porosity(rhob_corr, rho_matrix=2.65, rho_fluid=1.00), 0.0, 0.45
    )
    nphi = std_df["NPHI"].to_numpy(dtype=float)

    # Gas crossover correction in Zone 3: Gaymard-Poupon root-mean-square porosity recovery
    z3_mask = std_df["ZONES"] == "GAS_CROSSOVER_SAND"
    phit = np.where(
        z3_mask & np.isfinite(phid) & np.isfinite(nphi),
        np.sqrt(0.5 * (phid**2 + np.maximum(nphi, 0.0) ** 2)),
        phid,
    )
    phie = np.clip(effective_porosity(phit, phi_shale=0.08, vshale=vsh), 0.0, 0.45)

    # Zone 1 (100% wet clean sand) & Zone 2 (light oil sand) ground-truth checks
    z1_mask = std_df["ZONES"] == "CLEAN_WET_SAND"
    z2_mask = std_df["ZONES"] == "LIGHT_OIL_SAND"
    z4_mask = std_df["ZONES"] == "LAMINATED_THIN_BED"
    z5_mask = std_df["ZONES"] == "TIGHT_ANHYDRITE"
    z7_mask = std_df["ZONES"] == "UNLOGGED_SPLICE_GAP"

    rt = std_df["RT"].to_numpy(dtype=float)
    sw_archie = archie_saturation(
        rt=rt, rw=bundle.rw_ohm_m, phit=np.where(phit > 1e-4, phit, np.nan)
    )
    qv = np.where(vsh > 0.05, 0.45 * vsh, 0.0)
    sw_ws = waxman_smits_saturation(
        rt=rt,
        rw=bundle.rw_ohm_m,
        phit=np.where(phit > 1e-4, phit, np.nan),
        Qv=qv,
        B=6.5,
        m=2.0,
        n=2.0,
    )
    swt = np.where(z4_mask, sw_ws, sw_archie)

    # Assert exact recovery on Zones 1–5
    assert np.isclose(np.nanmean(phit[z1_mask]), gt["CLEAN_WET_SAND"]["phi"], atol=1e-3)
    assert np.isclose(np.nanmean(swt[z1_mask]), 1.0, atol=1e-3)
    assert np.isclose(np.nanmean(swt[z2_mask]), gt["LIGHT_OIL_SAND"]["sw"], atol=0.03)
    assert (
        np.nanmean(phid[z3_mask]) > np.nanmean(nphi[z3_mask]) + 0.15
    )  # clear gas crossover
    assert np.isclose(
        np.nanmean(phit[z3_mask]), gt["GAS_CROSSOVER_SAND"]["phi"], atol=0.03
    )

    # Zone 4: Thomas-Stieber recovers Vlam=0.40 & phi_sand=0.30, and Waxman-Smits < Archie
    tb = ThinBeds(dry_sand_poro=0.30, dry_shale_poro=0.08)
    vlam, _vdis, _vsd, phi_sd, _vstr, _, _ = tb.litho_poro_fraction(
        phit[z4_mask], vsh[z4_mask]
    )
    assert np.isclose(np.nanmean(vlam), 0.40, atol=0.02)
    assert np.isclose(np.nanmean(phi_sd), 0.30, atol=0.02)
    assert np.nanmean(sw_ws[z4_mask]) < np.nanmean(sw_archie[z4_mask])

    # Zone 5: Tight anhydrite has 0 porosity
    assert np.nanmax(phit[z5_mask]) <= 1e-4

    # Zone 7: 4 sentinel -999.25 rows swept to NaN; remaining valid oil sand recovers ground truth
    assert (
        int(std_df.loc[z7_mask, "RHOB"].isna().sum())
        == gt["UNLOGGED_SPLICE_GAP"]["sentinel_null_rows"]
    )
    assert np.isclose(np.nanmean(swt[z7_mask]), 0.25, atol=0.03)

    # 5. Permeability & Gap-Capped Reservoir Summary
    perm = timur_permeability(np.maximum(phit, 1e-4), np.clip(swt, 0.05, 1.0))
    perm = np.where(z5_mask, 0.001, perm)

    eval_df = std_df.copy()
    eval_df["VSHALE"] = vsh
    eval_df["PHIT"] = phit
    eval_df["PHIE"] = phie
    eval_df["SWT"] = np.where(np.isfinite(swt), swt, 1.0)
    eval_df["PERM"] = np.where(np.isfinite(perm), perm, 0.001)

    ressum_df = calc_reservoir_summary(
        depth=eval_df["DEPTH"].to_numpy(dtype=float),
        vshale=eval_df["VSHALE"].to_numpy(dtype=float),
        phit=eval_df["PHIT"].to_numpy(dtype=float),
        swt=eval_df["SWT"].to_numpy(dtype=float),
        perm=eval_df["PERM"].to_numpy(dtype=float),
        zones=eval_df["ZONES"].to_numpy(),
        cutoffs={"VSHALE": 0.45, "PHIT": 0.08, "SWT": 0.65},
    )
    pay_rows = ressum_df[ressum_df["flag"].astype(str).str.lower() == "pay"]
    by_zone = {str(r["zones"]): r for _, r in pay_rows.iterrows()}

    # Zone 1 (wet sand) & Zone 5 (tight anhydrite) have strictly ZERO net pay
    assert float(by_zone["CLEAN_WET_SAND"]["net"]) == 0.0
    assert float(by_zone["TIGHT_ANHYDRITE"]["net"]) == 0.0
    # Zone 2 (oil) & Zone 3 (gas) have substantial net pay
    assert float(by_zone["LIGHT_OIL_SAND"]["net"]) >= 18.0
    assert float(by_zone["GAS_CROSSOVER_SAND"]["net"]) >= 13.0
    # Zone 7: stratigraphic gross span is 35 m, but the 15 m unlogged gap MUST NOT inflate net pay!
    assert float(by_zone["UNLOGGED_SPLICE_GAP"]["gross"]) == 35.0
    assert float(by_zone["UNLOGGED_SPLICE_GAP"]["net"]) <= 20.5
    assert float(by_zone["UNLOGGED_SPLICE_GAP"]["ntg"]) <= 0.60

    # 6. Log Upscaling & Exact HCPV Conservation (< 1e-6 relative error)
    upscaled = upscale_logs(
        eval_df,
        cell_size=2.0,
        by_zone=True,
        cutoffs={"VSHALE": 0.45, "PHIT": 0.08, "SWT": 0.65},
        net_only=False,
    )
    hcpv_qc = verify_hcpv_conservation(eval_df, upscaled, rtol=1e-6)
    assert hcpv_qc["conserved"] is True
    assert hcpv_qc["rel_error"] < 1e-6

    # 7. Eclipse SWOF ASCII Deck Export & Post-Formatting Compiler Gate (GATE-11 == PASS)
    swof = generate_swof_table(
        n_points=21,
        model="corey",
        swirr=0.18,
        sor=0.22,
        krw_max=0.35,
        kro_max=0.90,
        nw=2.8,
        no=2.2,
    )
    gate = validate_simulator_deck_ascii(swof["swof_keyword"])
    assert gate.status == "PASS"
    assert gate.metrics["error_count"] == 0
