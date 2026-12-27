import type { WellSummaryItem } from '$lib/api/schema';
import { toFiniteOrNull } from './numericGuards.ts';

export interface CurveCoverageEntry {
	coverage_pct: number;
	min_depth: number | null;
	max_depth: number | null;
	valid_count: number;
	source?: string;
}

export type CurveGroupId = 'depth' | 'core_logs' | 'qc_lith' | 'sgr' | 'aux_logs' | 'computed';

export interface CurveGroupDef {
	id: CurveGroupId;
	label: string;
	shortLabel: string;
	curves: readonly string[];
}

export const CURVE_GROUPS: readonly CurveGroupDef[] = [
	{
		id: 'depth',
		label: 'Depth & Survey',
		shortLabel: 'Depth',
		curves: ['TVD', 'TVDSS']
	},
	{
		id: 'core_logs',
		label: 'Triple-Combo',
		shortLabel: 'Core',
		curves: ['GR', 'RT', 'NPHI', 'RHOB']
	},
	{
		id: 'qc_lith',
		label: 'Borehole QC & Lithology',
		shortLabel: 'QC/PEF',
		curves: ['CALI', 'BS', 'DRHO', 'PEF']
	},
	{
		id: 'sgr',
		label: 'Spectral Gamma Ray',
		shortLabel: 'SGR',
		curves: ['CGR', 'POTA', 'THOR', 'URAN']
	},
	{
		id: 'aux_logs',
		label: 'Sonic & Resistivity',
		shortLabel: 'Aux',
		curves: ['DTC', 'DTS', 'RM', 'RS', 'RXO', 'SP']
	},
	{
		id: 'computed',
		label: 'Computed Petrophysics',
		shortLabel: 'Petro',
		curves: ['VCLAY', 'PHIT', 'PERM', 'SWT', 'ROCK_FLAG', 'PERM_TRANS', 'SHF']
	}
] as const;

export const ALL_MATRIX_CURVES: readonly string[] = CURVE_GROUPS.flatMap((g) => [...g.curves]);

export type InspectorCurveTab = 'summary' | 'core_qc' | 'sgr_aux' | 'computed' | 'all';

export interface InspectorCurveTabDef {
	id: InspectorCurveTab;
	label: string;
	curves: readonly string[];
}

export const INSPECTOR_CURVE_TABS: readonly InspectorCurveTabDef[] = [
	{
		id: 'summary',
		label: 'Suite',
		curves: []
	},
	{
		id: 'core_qc',
		label: 'Core & QC',
		curves: ['TVD', 'TVDSS', 'GR', 'RT', 'NPHI', 'RHOB', 'CALI', 'DRHO', 'PEF']
	},
	{
		id: 'sgr_aux',
		label: 'SGR & Aux',
		curves: ['CGR', 'POTA', 'THOR', 'URAN', 'BS', 'DTC', 'DTS', 'RM', 'RS', 'RXO']
	},
	{
		id: 'computed',
		label: 'Computed',
		curves: ['VCLAY', 'PHIT', 'PERM', 'SWT', 'ROCK_FLAG', 'PERM_TRANS', 'SHF']
	},
	{
		id: 'all',
		label: 'All',
		curves: ALL_MATRIX_CURVES
	}
] as const;

export interface CurveMeta {
	label: string;
	unit: string;
	description: string;
	group: CurveGroupId;
}

export const CURVE_META: Record<string, CurveMeta> = {
	TVD: {
		label: 'TVD',
		unit: 'm',
		description: 'True Vertical Depth (curve or computed from directional survey)',
		group: 'depth'
	},
	TVDSS: {
		label: 'TVDSS',
		unit: 'm',
		description: 'True Vertical Depth Sub-Sea (TVD − DF elevation)',
		group: 'depth'
	},
	GR: {
		label: 'GR',
		unit: 'GAPI',
		description: 'Total Gamma Ray',
		group: 'core_logs'
	},
	RT: {
		label: 'RT',
		unit: 'ohm.m',
		description: 'Deep / True Formation Resistivity',
		group: 'core_logs'
	},
	NPHI: {
		label: 'NPHI',
		unit: 'v/v',
		description: 'Neutron Porosity',
		group: 'core_logs'
	},
	RHOB: {
		label: 'RHOB',
		unit: 'g/cc',
		description: 'Bulk Density',
		group: 'core_logs'
	},
	CALI: {
		label: 'CALI',
		unit: 'in',
		description: 'Borehole Caliper (washout / mudcake QC)',
		group: 'qc_lith'
	},
	BS: {
		label: 'BS',
		unit: 'in',
		description: 'Bit Size (reference for CALI − BS washout)',
		group: 'qc_lith'
	},
	DRHO: {
		label: 'DRHO',
		unit: 'g/cc',
		description: 'Bulk Density Correction (pad-contact QC)',
		group: 'qc_lith'
	},
	PEF: {
		label: 'PEF',
		unit: 'b/e',
		description: 'Photoelectric Factor (lithology & barite mud screening)',
		group: 'qc_lith'
	},
	CGR: {
		label: 'CGR',
		unit: 'GAPI',
		description: 'Computed (Uranium-Free) Gamma Ray (K + Th)',
		group: 'sgr'
	},
	POTA: {
		label: 'POTA',
		unit: '%',
		description: 'Spectral Potassium Concentration',
		group: 'sgr'
	},
	THOR: {
		label: 'THOR',
		unit: 'ppm',
		description: 'Spectral Thorium Concentration',
		group: 'sgr'
	},
	URAN: {
		label: 'URAN',
		unit: 'ppm',
		description: 'Spectral Uranium Concentration',
		group: 'sgr'
	},
	DTC: {
		label: 'DTC',
		unit: 'us/ft',
		description: 'Compressional Sonic Slowness',
		group: 'aux_logs'
	},
	DTS: {
		label: 'DTS',
		unit: 'us/ft',
		description: 'Shear Sonic Slowness',
		group: 'aux_logs'
	},
	RM: {
		label: 'RM',
		unit: 'ohm.m',
		description: 'Medium Resistivity',
		group: 'aux_logs'
	},
	RS: {
		label: 'RS',
		unit: 'ohm.m',
		description: 'Shallow Resistivity',
		group: 'aux_logs'
	},
	RXO: {
		label: 'RXO',
		unit: 'ohm.m',
		description: 'Flushed-Zone Resistivity',
		group: 'aux_logs'
	},
	SP: {
		label: 'SP',
		unit: 'mV',
		description: 'Spontaneous Potential',
		group: 'aux_logs'
	},
	VCLAY: {
		label: 'VCLAY',
		unit: 'v/v',
		description: 'Shale / Clay Volume (VCLAY / VSH)',
		group: 'computed'
	},
	PHIT: {
		label: 'PHIT',
		unit: 'v/v',
		description: 'Total Porosity',
		group: 'computed'
	},
	PERM: {
		label: 'PERM',
		unit: 'mD',
		description: 'Permeability',
		group: 'computed'
	},
	SWT: {
		label: 'SWT',
		unit: 'v/v',
		description: 'Total Water Saturation',
		group: 'computed'
	},
	ROCK_FLAG: {
		label: 'ROCK_FLAG',
		unit: 'class',
		description: 'Discrete Rock Type Flag (DRT)',
		group: 'computed'
	},
	PERM_TRANS: {
		label: 'PERM_TRANS',
		unit: 'mD',
		description: 'Rock-Type Permeability Transform',
		group: 'computed'
	},
	SHF: {
		label: 'SHF',
		unit: 'v/v',
		description: 'Saturation Height Function (Sw from Pc / HAFWL)',
		group: 'computed'
	}
};

export type CoverageTier = 'full' | 'partial' | 'sparse' | 'missing';

export interface CurveCellStatus {
	present: boolean;
	coveragePct: number | null;
	tier: CoverageTier;
	minDepth: number | null;
	maxDepth: number | null;
	validCount: number | null;
	source: string | null;
}

export function getCurveCellStatus(
	w: WellSummaryItem,
	curve: string,
	presentInScope: boolean,
	activeZone?: string | null
): CurveCellStatus {
	if (!presentInScope) {
		return {
			present: false,
			coveragePct: null,
			tier: 'missing',
			minDepth: null,
			maxDepth: null,
			validCount: null,
			source: null
		};
	}

	const cUp = curve.toUpperCase();
	const cov = w.curve_coverage?.[cUp];
	const covPct = toFiniteOrNull(cov?.coverage_pct);
	const minDepth = toFiniteOrNull(cov?.min_depth);
	const maxDepth = toFiniteOrNull(cov?.max_depth);
	const validCount = toFiniteOrNull(cov?.valid_count);
	const source = cov?.source ?? null;

	// When scoped to a specific formation, whole-well coverage_pct may differ from in-zone fraction;
	// estimate span overlap against zone top/base if available, otherwise fall back to present ('full').
	if (activeZone && activeZone.trim().length > 0) {
		const topEntry = (w.formation_tops ?? []).find(
			(t) => t.name.trim().toLowerCase() === activeZone.trim().toLowerCase()
		);
		const zTop = toFiniteOrNull(topEntry?.depth);
		const zBase = toFiniteOrNull(topEntry?.base_depth);
		if (zTop !== null && zBase !== null && zBase > zTop && minDepth !== null && maxDepth !== null) {
			const overlap = Math.max(0, Math.min(maxDepth, zBase) - Math.max(minDepth, zTop));
			const spanPct = Math.round(Math.min(100, (overlap / (zBase - zTop)) * 100) * 10) / 10;
			const tier: CoverageTier =
				spanPct >= 90 ? 'full' : spanPct >= 50 ? 'partial' : spanPct > 0 ? 'sparse' : 'partial';
			return {
				present: true,
				coveragePct: spanPct,
				tier,
				minDepth,
				maxDepth,
				validCount,
				source
			};
		}
		return {
			present: true,
			coveragePct: null,
			tier: 'full',
			minDepth,
			maxDepth,
			validCount,
			source
		};
	}

	if (covPct === null) {
		return {
			present: true,
			coveragePct: null,
			tier: 'full',
			minDepth,
			maxDepth,
			validCount,
			source
		};
	}

	const tier: CoverageTier =
		covPct >= 90 ? 'full' : covPct >= 50 ? 'partial' : covPct > 0 ? 'sparse' : 'missing';

	return {
		present: covPct > 0,
		coveragePct: covPct,
		tier,
		minDepth,
		maxDepth,
		validCount,
		source
	};
}

export function coverageTierGlyph(tier: CoverageTier): string {
	switch (tier) {
		case 'full':
			return '●';
		case 'partial':
			return '◐';
		case 'sparse':
			return '◔';
		default:
			return '○';
	}
}

export function formatCurveHeaderTitle(curve: string): string {
	const meta = CURVE_META[curve.toUpperCase()];
	if (!meta) return curve;
	return `${meta.label} (${meta.unit}) — ${meta.description}`;
}

export function buildCurveCoverageCsv(
	wells: WellSummaryItem[],
	curves: readonly string[],
	hasCurveFn: (w: WellSummaryItem, curve: string) => boolean,
	activeZone?: string | null
): Array<Record<string, string | number>> {
	return wells.map((w) => {
		const row: Record<string, string | number> = {
			Well: w.name,
			Scope: activeZone && activeZone.trim() ? activeZone : 'Whole Well',
			Rows: w.depth_count ?? w.row_count ?? 0
		};
		for (const c of curves) {
			const status = getCurveCellStatus(w, c, hasCurveFn(w, c), activeZone);
			if (!status.present) {
				row[c] = '0%';
			} else if (status.coveragePct !== null) {
				row[c] = `${status.coveragePct.toFixed(1)}%`;
			} else {
				row[c] = 'Present';
			}
		}
		return row;
	});
}
