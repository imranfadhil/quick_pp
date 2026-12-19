import { toFiniteOrNull } from './numericGuards.ts';

const FLAG_ORDER: Record<string, number> = {
	ALL: 0,
	ROCK: 1,
	RES: 2,
	PAY: 3
};

function fmtBasisCutoffs(
	flag: string,
	vshCut: number | null,
	phiCut: number | null,
	swCut: number | null,
	phiCol: string,
	swCol: string
): string {
	const parts: string[] = [];
	if ((flag === 'ROCK' || flag === 'RES' || flag === 'PAY') && phiCut !== null) {
		parts.push(`${phiCol} >= ${phiCut}`);
	}
	if ((flag === 'RES' || flag === 'PAY') && vshCut !== null) {
		parts.push(`VSH <= ${vshCut}`);
	}
	if (flag === 'PAY' && swCut !== null) {
		parts.push(`${swCol} <= ${swCut}`);
	}
	return parts.length > 0 ? parts.join(', ') : 'None';
}

export function sortWellSummaryRows<T extends Record<string, any>>(rows: T[]): T[] {
	return [...rows].sort((a, b) => {
		const wCmp = String(a.well_name ?? '').localeCompare(String(b.well_name ?? ''));
		if (wCmp !== 0) return wCmp;
		const topA = toFiniteOrNull(a.top) ?? 0;
		const topB = toFiniteOrNull(b.top) ?? 0;
		if (topA !== topB) return topA - topB;
		const zCmp = String(a.zone ?? '').localeCompare(String(b.zone ?? ''));
		if (zCmp !== 0) return zCmp;
		const fA = FLAG_ORDER[String(a.flag ?? 'PAY').toUpperCase()] ?? 99;
		const fB = FLAG_ORDER[String(b.flag ?? 'PAY').toUpperCase()] ?? 99;
		return fA - fB;
	});
}

export function buildZonalVolumetricsCsvRows(
	zonalSummary: Record<string, any>[],
	options?: { includeMeanAndAssocGas?: boolean }
): Record<string, any>[] {
	const includeExtra = options?.includeMeanAndAssocGas ?? false;
	return zonalSummary.map((z) => {
		const flagUsed = String(z.flag_used ?? 'PAY').toUpperCase();
		const satBasis = z.sat_basis ?? 'total';
		const phiCol = satBasis === 'effective' ? 'PHIE' : 'PHIT';
		const swCol = satBasis === 'effective' ? 'SWE' : 'SWT';
		const vshCut = toFiniteOrNull(z.vsh_cut);
		const phiCut = toFiniteOrNull(z.phi_cut);
		const swCut = toFiniteOrNull(z.sw_cut);
		const cutoffsApplied =
			z.cutoffs_applied ?? fmtBasisCutoffs(flagUsed, vshCut, phiCut, swCut, phiCol, swCol);

		const row: Record<string, any> = {
			Zone: z.zone,
			Wells: z.well_count,
			Flag_Used: flagUsed,
			Sat_Basis: satBasis,
			Saturation_Method: z.saturation_method ?? 'log_average',
			Thickness_Basis: z.thickness_basis ?? 'MD',
			MD_Fallback_Wells: Array.isArray(z.md_fallback_wells)
				? z.md_fallback_wells.join('; ')
				: '',
			VSH_Cut_vv: vshCut ?? '',
			Phi_Cut_vv: phiCut ?? '',
			Sw_Cut_vv: swCut ?? '',
			Cutoffs_Applied: cutoffsApplied,
			Gross_m: toFiniteOrNull(z.mean_gross) ?? '',
			Net_Pay_m: toFiniteOrNull(z.mean_net_pay) ?? '',
			NTG_pay_vv: toFiniteOrNull(z.ntg_pay) ?? '',
			Phi_pay_vv: toFiniteOrNull(z.mean_phit ?? z.mean_phie) ?? '',
			Sw_pay_vv: toFiniteOrNull(z.mean_sw) ?? '',
			Phi_h_m: toFiniteOrNull(z.mean_phi_h) ?? '',
			Kh_mD_m: toFiniteOrNull(z.mean_kh) ?? '',
			HCPT_m: toFiniteOrNull(z.mean_hcpt) ?? '',
			Mode: z.mode,
			Area_Acres: toFiniteOrNull(z.area_mean) ?? '',
			GRV_10e6_m3: toFiniteOrNull(z.grv_mean) ?? '',
			STOIIP_1P_MMbbl: toFiniteOrNull(z.stoiip?.p90) ?? 0,
			STOIIP_2P_MMbbl: toFiniteOrNull(z.stoiip?.p50) ?? 0,
			STOIIP_3P_MMbbl: toFiniteOrNull(z.stoiip?.p10) ?? 0
		};
		if (includeExtra) {
			row.STOIIP_Mean_MMbbl = toFiniteOrNull(z.stoiip?.mean) ?? 0;
		}
		row.Rec_Oil_2P_MMbbl = toFiniteOrNull(z.rec_oil?.p50) ?? 0;
		row.GIIP_1P_Bcf = toFiniteOrNull(z.giip?.p90) ?? 0;
		row.GIIP_2P_Bcf = toFiniteOrNull(z.giip?.p50) ?? 0;
		row.GIIP_3P_Bcf = toFiniteOrNull(z.giip?.p10) ?? 0;
		row.Rec_Gas_2P_Bcf = toFiniteOrNull(z.rec_gas?.p50) ?? 0;
		if (includeExtra) {
			row.Assoc_Gas_2P_Bcf = toFiniteOrNull(z.assoc_gas?.p50) ?? 0;
		}
		row.OWC = toFiniteOrNull(z.contacts?.owc) ?? '';
		row.GOC = toFiniteOrNull(z.contacts?.goc) ?? '';
		row.GWC = toFiniteOrNull(z.contacts?.gwc) ?? '';
		return row;
	});
}

export function buildWellMatrixCsvRows(
	wellSummary: Record<string, any>[]
): Record<string, any>[] {
	const sorted = sortWellSummaryRows(wellSummary);
	const hasShf = sorted.some((w) => toFiniteOrNull(w.sw_shf) !== null);
	const hasFaultBlock = sorted.some((w) => Boolean(w.fault_block));
	const hasPressureSystem = sorted.some((w) => Boolean(w.pressure_system));

	return sorted.map((w) => {
		const flag = String(w.flag ?? 'PAY').toUpperCase();
		const netVal = toFiniteOrNull(w.net ?? w.net_pay);
		const isZeroNet = netVal !== null && netVal <= 0;
		const phiVal = isZeroNet ? null : toFiniteOrNull(w.phit ?? w.phie);
		const swVal = isZeroNet ? null : toFiniteOrNull(w.sw);
		const shfVal = isZeroNet ? null : toFiniteOrNull(w.sw_shf);
		const permVal = isZeroNet ? null : toFiniteOrNull(w.perm_geom);
		const satBasis = w.sat_basis ?? '';
		const phiCol = w.phi_basis_col ?? (satBasis === 'effective' ? 'PHIE' : 'PHIT');
		const swCol = w.sw_basis_col ?? (satBasis === 'effective' ? 'SWE' : 'SWT');
		const vshCut = toFiniteOrNull(w.vsh_cut);
		const phiCut = toFiniteOrNull(w.phi_cut);
		const swCut = toFiniteOrNull(w.sw_cut);
		const cutoffsApplied =
			w.cutoffs_applied ?? fmtBasisCutoffs(flag, vshCut, phiCut, swCut, phiCol, swCol);

		const r: Record<string, any> = {
			well_name: w.well_name,
			zone: w.zone
		};
		if (hasFaultBlock) {
			r.fault_block = w.fault_block ?? '';
		}
		if (hasPressureSystem) {
			r.pressure_system = w.pressure_system ?? '';
		}
		r.flag = flag;
		r.cutoffs_applied = cutoffsApplied;
		r.vsh_cut_vv = vshCut ?? '';
		r.phi_cut_vv = phiCut ?? '';
		r.sw_cut_vv = swCut ?? '';
		r.sat_basis = satBasis;
		const thicknessBasis = String(w.thickness_basis ?? w.depth_basis ?? 'MD').toUpperCase();
		r.thickness_basis = thicknessBasis;
		r.md_fallback = w.md_fallback ?? thicknessBasis === 'MD';
		r.top_m = toFiniteOrNull(w.top) ?? '';
		r.bottom_m = toFiniteOrNull(w.bottom) ?? '';
		r.gross_m = toFiniteOrNull(w.gross) ?? '';
		r.net_m = netVal ?? '';
		r.ntg_vv = toFiniteOrNull(w.ntg ?? w.ntg_pay) ?? '';
		r.net_oil_pay_m = toFiniteOrNull(w.net_oil_pay) ?? 0;
		r.net_gas_pay_m = toFiniteOrNull(w.net_gas_pay) ?? 0;
		r.phi_vv = phiVal ?? '';
		r.sw_vv = swVal ?? '';
		if (hasShf) {
			r.sw_shf_vv = shfVal ?? '';
		}
		r.perm_geom_mD = permVal ?? '';
		r.phi_h_m = toFiniteOrNull(w.phi_h) ?? (netVal !== null && phiVal !== null ? Number((netVal * phiVal).toFixed(2)) : 0);
		r.kh_mD_m = toFiniteOrNull(w.kh) ?? (netVal !== null && permVal !== null ? Number((netVal * permVal).toFixed(2)) : 0);
		r.hcpt_m = toFiniteOrNull(w.hcpt) ?? 0;
		r.curves_used = w.curves_used
			? `VSH=${w.curves_used.vsh ?? 'None'}; PHI=${w.curves_used.phi ?? 'None'}; SW=${w.curves_used.sw ?? 'None'}; PERM=${w.curves_used.perm ?? 'None'}`
			: '';
		return r;
	});
}
