# API Reference Overview (`quick_pp`)

`quick_pp` uses lazy imports (`PEP 562` `__getattr__`) so importing `quick_pp.constants` or `quick_pp.core.units` never loads plotting, ML, or web dependencies. Start with the [5-Minute Quickstart](../getting-started/quickstart.md) or jump to a module below:

| Domain | Modules |
| :--- | :--- |
| **Core & Ingestion** | [`core` & `constants`](core.md) (SSOT constants, Energistics UoM, RFC 7807 errors, lineage DAG, depth-interval) · [`plotter`, `las_handler`, `handover`](plotter.md) |
| **Borehole QC & Conditioning** | [`qaqc`, `environment`, `borehole_corrections`, `depth_alignment`, `imputation`](qaqc.md) · [`conditioning`](conditioning.md) (Huber resolution enhancement) |
| **Lithology & Porosity** | [`lithology`](lithology.md) (SSC, Carbonate, Thomas-Stieber, Multi-Mineral) · [`porosity`](porosity.md) (porosity, $\rho_{fl}$, HC correction) · [`source_rock`](source_rock.md) (TOC / LOM) |
| **Saturation & Basis** | [`saturation`](saturation.md) (Archie, Waxman-Smits, Dual Water, Simandoux, Indonesian, $m(\phi)$, SHF, `ContactOptimizer`) · [`basis`](basis.md) (`PHIT`/`SWT` vs. `PHIE`/`SWE`) |
| **Permeability & DST** | [`permeability`](permeability.md) (Choo, Kozeny-Carman, Timur, Tixier, Coates, Morris-Biggs) · [`dst_calibration`](dst_calibration.md) (single/commingled $kh$) |
| **Core, SCAL & Rock Typing** | [`core_analysis`](core_analysis.md) (depth shift, parity, auto-facies, $P_c$) · [`scal`](scal.md) (stress, Klinkenberg, Corey/LET, `SWOF`) · [`rock_type` & `fluid_type`](rock_type.md) (FZI, $r_{35}$, RFN, FPT) · [`geostatistics`](geostatistics.md) (Cloud Transform) |
| **Volumetrics & Deliverables** | [`ressum`](ressum.md) (cutoffs, zonal sums) · [`uncertainty`](uncertainty.md) (Iman-Conover LHS) · [`upscaling`](upscaling.md) (Cardwell-Parsons blocking) · [`deliverables`](deliverables.md) (`GATE-01`–`GATE-11`, Petrel/ECLIPSE/CMG/PRMS) |
| **Rock Physics & ML** | [`rock_physics`](rock_physics.md) (elastic moduli, Gassmann, 1D geomechanics) · [`machine_learning`](machine_learning.md) (PIML features, blind-well CV, Conformal `[P10, P90]`) |

::: quick_pp
    options:
      members: false
