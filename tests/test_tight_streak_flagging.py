import unittest

import numpy as np
import pandas as pd

from quick_pp.app.backend.services.workspace import (
    WorkspaceHCCorrectionRequest,
    WorkspaceLithologyRequest,
    WorkspacePorosityRequest,
    WorkspaceReservoirSummaryRequest,
    WorkspaceSaturationRequest,
    _isolated_evaluation,
    _IsolatedEvaluation,
    workspace_hc_correction,
    workspace_lithology,
    workspace_porosity,
    workspace_reservoir_summary,
    workspace_saturation,
)
from quick_pp.machine_learning.feature_engineering import (
    evaluate_tight_streak_flagging,
    tight_streak_flagging_from_df,
)


class TestTightStreakFlaggingCore(unittest.TestCase):
    def test_detects_calcite_dogger_and_applies_multilog_guards(self):
        n = 12
        # Baseline porous sand
        nphi = np.full(n, 0.20)
        rhob = np.full(n, 2.35)
        gr = np.full(n, 35.0)
        pef = np.full(n, 2.0)
        rt = np.full(n, 15.0)
        dtc = np.full(n, 78.0)
        badhole = np.zeros(n, dtype=bool)
        coal = np.zeros(n, dtype=bool)

        # Indices 2, 3, 4: clean calcite dogger (with 1-pt interior dip at idx 3 tested via bridging)
        rhob[[2, 4]] = 2.72
        nphi[[2, 4]] = 0.01
        pef[[2, 4]] = 5.0
        dtc[[2, 4]] = 50.0
        rt[[2, 4]] = 60.0
        # idx 3: interior noisy sample slightly below rhob threshold
        rhob[3] = 2.63
        nphi[3] = 0.05

        # Index 6: dense high-GR shale (should be rejected by GR guard)
        rhob[6] = 2.74
        nphi[6] = 0.05
        gr[6] = 115.0
        pef[6] = 3.5

        # Index 8: conductive pyrite spike (high RHOB, low RT -> rejected by RT guard)
        rhob[8] = 3.10
        nphi[8] = 0.02
        gr[8] = 40.0
        pef[8] = 14.0
        rt[8] = 0.5

        # Index 10: badhole (rejected by badhole guard)
        rhob[10] = 2.75
        nphi[10] = 0.01
        badhole[10] = True

        mask, minerals, diag = evaluate_tight_streak_flagging(
            nphi=nphi,
            rhob=rhob,
            gr=gr,
            gr_max=75.0,
            pef=pef,
            pef_min=2.6,
            rt=rt,
            rt_min=5.0,
            dtc=dtc,
            dtc_max=65.0,
            badhole_mask=badhole,
            coal_mask=coal,
            exclude_badhole=True,
            bridge_gap=1,
            mineral_mode="CALCITE",
        )

        # Indices 2, 3 (bridged), 4 flagged; 6, 8, 10 rejected
        self.assertEqual(list(np.flatnonzero(mask)), [2, 3, 4])
        self.assertTrue(all(minerals[i] == "CALCITE" for i in (2, 3, 4)))
        self.assertEqual(diag["rejected_badhole"], 1)
        self.assertEqual(diag["rejected_gr"], 1)
        self.assertEqual(diag["rejected_rt"], 1)
        self.assertEqual(diag["final_count"], 3)

    def test_auto_mineral_id_distinguishes_cements_and_skips_barite_pef(self):
        df = pd.DataFrame(
            {
                "DEPTH": [1000.0, 1000.5, 1001.0, 1001.5, 1002.0, 1002.5],
                # 0: Calcite, 1: Dolomite, 2: Anhydrite, 3: Tight quartz, 4: Siderite, 5: Barite-corrupted PEF + high RHOMAA (dolomite fallback)
                "RHOB": [2.71, 2.86, 2.98, 2.66, 3.20, 2.84],
                "NPHI": [0.00, 0.01, -0.01, -0.01, 0.05, 0.01],
                "GR": [25.0, 25.0, 20.0, 25.0, 35.0, 25.0],
                "PEF": [5.0, 3.2, 5.1, 1.85, 12.0, 18.0],
                "RT": [50.0, 60.0, 200.0, 40.0, 20.0, 50.0],
            }
        )
        mask, minerals, diag = tight_streak_flagging_from_df(
            df,
            rhob_min=2.66,
            nphi_max=0.10,
            rhomaa_min=2.68,
            gr_max=75.0,
            pef_min=2.5,  # idx 3 has PEF=1.85 -> rejected when pef_min set; disable pef_min below
            bridge_gap=0,
            mineral_mode="AUTO",
        )
        # idx 3 rejected by pef_min=2.5; idx 5 has PEF=18 (>10 barite -> auto-skipped guard, RHOMAA fallback -> DOLOMITE)
        self.assertFalse(mask.iloc[3])
        self.assertTrue(mask.iloc[5])
        self.assertEqual(minerals.iloc[0], "CALCITE")
        self.assertEqual(minerals.iloc[1], "DOLOMITE")
        self.assertEqual(minerals.iloc[2], "ANHYDRITE")
        self.assertEqual(minerals.iloc[4], "SIDERITE")
        self.assertEqual(minerals.iloc[5], "DOLOMITE")
        self.assertEqual(diag["rejected_pef"], 1)


class TestTightStreakWorkspaceIntegration(unittest.TestCase):
    def setUp(self):
        depths = np.arange(3000.0, 3010.0, 0.5)
        n = len(depths)
        self.project_id = 9998
        self.well_name = "TEST_TIGHT_WELL"

        # Clean porous sand baseline with slight clay (VCLAY > 0)
        nphi = np.full(n, 0.22)
        rhob = np.full(n, 2.38)
        gr = np.full(n, 45.0)
        rt = np.full(n, 10.0)

        # Calcite dogger at 3003.0 - 3004.5 (slightly shaly/partially tight so VCLAY > 0 and PHID > 0 with rho_calc=2.71)
        dogger_mask = (depths >= 3003.0) & (depths <= 3004.5)
        nphi[dogger_mask] = 0.04
        rhob[dogger_mask] = 2.67
        gr[dogger_mask] = 35.0
        rt[dogger_mask] = 250.0

        self.df = pd.DataFrame(
            {
                "DEPTH": depths,
                "DEPT": depths,
                "NPHI": nphi,
                "RHOB": rhob,
                "GR": gr,
                "RT": rt,
                "CALI": np.full(n, 8.5),
                "BS": np.full(n, 8.5),
                "BADHOLE": np.zeros(n),
                "COAL_FLAG": np.zeros(n),
            }
        )
        self.isolated = _IsolatedEvaluation(
            project_id=self.project_id,
            well_name=self.well_name,
            data=self.df.copy(),
        )
        self.token = _isolated_evaluation.set(self.isolated)

    def tearDown(self):
        _isolated_evaluation.reset(self.token)

    def test_tight_override_preserves_vclay_updates_rhom_and_does_not_force_swt_one(
        self,
    ):
        ov = [
            {
                "id": "ov-tight-1",
                "top": 3003.0,
                "bottom": 3004.5,
                "coalMode": "keep",
                "badholeMode": "keep",
                "tightMode": "flag",
                "tightMineral": "CALCITE",
                "enabled": True,
            }
        ]
        # 1. Lithology
        lith_req = WorkspaceLithologyRequest(
            model="ssc",
            wet_clay_point=(0.45, 1.80),
            enable_coal_flagging=False,
            enable_tight_flagging=False,
            manual_overrides=ov,
            save=False,
        )
        lith_res = workspace_lithology(self.project_id, self.well_name, lith_req)
        df_lith = pd.DataFrame(lith_res["data"])
        dogger = (df_lith["DEPTH"] >= 3003.0) & (df_lith["DEPTH"] <= 3004.5)
        outside = ~dogger

        self.assertTrue((df_lith.loc[dogger, "TIGHT_FLAG"] == 1.0).all())
        self.assertTrue((df_lith.loc[outside, "TIGHT_FLAG"] == 0.0).all())
        # VCLAY preserved, VCALC = 1 - VCLAY, VSAND = VSILT = 0
        self.assertTrue((df_lith.loc[dogger, "VSAND"] == 0.0).all())
        self.assertTrue((df_lith.loc[dogger, "VSILT"] == 0.0).all())
        self.assertTrue(
            np.allclose(
                df_lith.loc[dogger, "VCALC"] + df_lith.loc[dogger, "VCLAY"],
                1.0,
                atol=1e-5,
            )
        )
        self.assertTrue((df_lith.loc[dogger, "VCALC"] > 0.5).all())
        self.assertTrue((df_lith.loc[outside, "VCALC"] == 0.0).all())
        self.assertEqual(lith_res["tight_summary"]["final_count"], int(dogger.sum()))

        # Merge lithology results into isolated well df for downstream porosity & saturation
        for col in df_lith.columns:
            if col != "DEPTH":
                self.isolated.data[col] = df_lith[col].to_numpy()

        # 2. Porosity (natural RHOM from VCALC -> rho_ma ~ 2.71 > 2.65, PHIT > 0 since RHOB=2.67)
        poro_req = WorkspacePorosityRequest(
            method="den",
            lithology_model="ssc",
            enable_coal_flagging=False,
            enable_tight_flagging=False,
            tight_force_zero_phi=False,
            manual_overrides=ov,
            save=False,
        )
        poro_res = workspace_porosity(self.project_id, self.well_name, poro_req)
        df_poro = pd.DataFrame(poro_res["data"])
        self.assertTrue((df_poro.loc[dogger, "RHOM"] >= 2.70).all())
        self.assertTrue((df_poro.loc[dogger, "PHIT"] > 0.01).all())

        for col in df_poro.columns:
            if col != "DEPTH":
                self.isolated.data[col] = df_poro[col].to_numpy()

        # 3. Saturation: SWT follows PHIT naturally (must NOT be forced to 1.0 when RT=80 & PHIT>0.02)
        sat_req = WorkspaceSaturationRequest(
            method="archie",
            rw_mode="pickett",
            rw_pickett=0.05,
            a=1.0,
            m=2.0,
            n=2.0,
            save=False,
        )
        sat_res = workspace_saturation(self.project_id, self.well_name, sat_req)
        df_sat = pd.DataFrame(sat_res["data"])
        self.assertTrue((df_sat.loc[dogger, "SWT"] < 1.0).all())

        for col in df_sat.columns:
            if col != "DEPTH":
                self.isolated.data[col] = df_sat[col].to_numpy()

        # 4. Reservoir Summary excludes TIGHT_FLAG=1 from RES_FLAG and PAY_FLAG
        ressum_req = WorkspaceReservoirSummaryRequest(
            cut_offs={"VSHALE": 0.5, "PHIT": 0.01, "SWT": 0.95},
            save=False,
        )
        rs_res = workspace_reservoir_summary(
            self.project_id, self.well_name, ressum_req
        )
        df_rs = pd.DataFrame(rs_res["flags"]["data"])
        self.assertTrue((df_rs.loc[dogger, "RES_FLAG"] == 0).all())
        self.assertTrue((df_rs.loc[dogger, "PAY_FLAG"] == 0).all())

    def test_dolomite_override_and_force_zero_phi_and_coal_precedence(self):
        ovs = [
            {
                "id": "ov-dolo",
                "top": 3003.0,
                "bottom": 3004.5,
                "tightMode": "flag",
                "tightMineral": "DOLOMITE",
                "enabled": True,
            },
            {
                "id": "ov-coal",
                "top": 3003.0,
                "bottom": 3003.5,
                "coalMode": "flag",
                "enabled": True,
            },
        ]
        lith_res = workspace_lithology(
            self.project_id,
            self.well_name,
            WorkspaceLithologyRequest(
                model="ssc",
                wet_clay_point=(0.45, 1.80),
                manual_overrides=ovs,
                save=False,
            ),
        )
        df_lith = pd.DataFrame(lith_res["data"])
        coal_rows = (df_lith["DEPTH"] >= 3003.0) & (df_lith["DEPTH"] <= 3003.5)
        dolo_rows = (df_lith["DEPTH"] > 3003.5) & (df_lith["DEPTH"] <= 3004.5)

        # Coal precedence over Tight
        self.assertTrue((df_lith.loc[coal_rows, "COAL_FLAG"] == 1.0).all())
        self.assertTrue((df_lith.loc[coal_rows, "TIGHT_FLAG"] == 0.0).all())
        self.assertTrue((df_lith.loc[coal_rows, "VCOAL"] == 1.0).all())
        # Remaining dogger gets VDOLO
        self.assertTrue((df_lith.loc[dolo_rows, "TIGHT_FLAG"] == 1.0).all())
        self.assertTrue((df_lith.loc[dolo_rows, "VDOLO"] > 0.5).all())

        for col in df_lith.columns:
            if col != "DEPTH":
                self.isolated.data[col] = df_lith[col].to_numpy()

        poro_res = workspace_porosity(
            self.project_id,
            self.well_name,
            WorkspacePorosityRequest(
                method="den",
                lithology_model="ssc",
                tight_force_zero_phi=True,
                manual_overrides=ovs,
                save=False,
            ),
        )
        df_poro = pd.DataFrame(poro_res["data"])
        self.assertTrue((df_poro.loc[dolo_rows, "RHOM"] >= 2.80).all())
        self.assertTrue((df_poro.loc[dolo_rows, "PHIT"] == 0.0).all())

    def test_hc_correction_skips_tight_flagged_intervals(self):
        # Give gas-like crossover on 3003-3004.5, then manually flag as tight -> HC correction must skip it
        df = self.df.copy()
        dogger = (df["DEPTH"] >= 3003.0) & (df["DEPTH"] <= 3004.5)
        df.loc[dogger, "NPHI"] = 0.02
        df.loc[dogger, "RHOB"] = 2.15
        self.isolated.data = df

        hc_res = workspace_hc_correction(
            self.project_id,
            self.well_name,
            WorkspaceHCCorrectionRequest(
                manual_overrides=[
                    {
                        "id": "ov-t",
                        "top": 3003.0,
                        "bottom": 3004.5,
                        "tightMode": "flag",
                        "tightMineral": "CALCITE",
                        "enabled": True,
                    }
                ],
                save=False,
            ),
        )
        df_hc = pd.DataFrame(hc_res["data"])
        self.assertTrue((df_hc.loc[dogger, "HC_FLAG"] == 0.0).all())

    def test_report_model_inference_ignores_tight_streak_cement_columns(self):
        """Clastic SSC wells with tight-streak VCALC/VDOLO/VANHY must not resolve as multi_mineral."""
        from quick_pp.app.backend.services.report import _resolve_report_litho_model_key

        df_ssc_tight = pd.DataFrame(
            {
                "VSAND": [0.70, 0.65, 0.0, 0.0, 0.68],
                "VSILT": [0.10, 0.12, 0.0, 0.0, 0.11],
                "VCLAY": [0.20, 0.23, 0.22, 0.18, 0.21],
                "VCALC": [0.0, 0.0, 0.78, 0.82, 0.0],
                "TIGHT_FLAG": [0.0, 0.0, 1.0, 1.0, 0.0],
            }
        )
        self.assertEqual(_resolve_report_litho_model_key(df_ssc_tight, ""), "ssc")
        self.assertEqual(_resolve_report_litho_model_key(df_ssc_tight, "ssc"), "ssc")

        # Non-tight VCALC with no explicit config key still resolves to multi_mineral
        df_mm = df_ssc_tight.copy()
        df_mm["TIGHT_FLAG"] = 0.0
        self.assertEqual(_resolve_report_litho_model_key(df_mm, ""), "multi_mineral")


if __name__ == "__main__":
    unittest.main()
