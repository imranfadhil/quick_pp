/**
 * Pure domain utilities for the Multi-Well Correlation / Well Section center pane:
 * - Default well-cap selection with persisted recent user selection
 * - Workflow-step -> track preset auto-mapping
 * - True multi-zone interval resolution (no non-contiguous bounding-box leaks)
 * - Honest datum flattening (Structural TVDSS, Flattened on Top, Flattened on FWL, MD)
 * - Inter-well formation top correlation links with sealing fault-block breaks
 * - Deterministic petrophysical scales & rock-type palette
 */

function matchesBlockSystem(
	top: { fault_block?: string | null; pressure_system?: string | null },
	selectedBlocks: string[],
	selectedPressureSystems: string[]
): boolean {
	if (selectedBlocks.length > 0) {
		const fb = (top.fault_block ?? '').trim().toUpperCase();
		if (!fb || !selectedBlocks.some((b) => b.trim().toUpperCase() === fb)) {
			return false;
		}
	}
	if (selectedPressureSystems.length > 0) {
		const ps = (top.pressure_system ?? '').trim().toUpperCase();
		if (!ps || !selectedPressureSystems.some((s) => s.trim().toUpperCase() === ps)) {
			return false;
		}
	}
	return true;
}

export type WellSectionPreset = 'geological' | 'qaqc' | 'reservoir' | 'fluid' | 'composite';
export type WellSectionQaqcLens =
	| 'norm'
	| 'env_corr'
	| 'env_delta'
	| 'bh_recon'
	| 'imputation'
	| 'badhole_causes'
	| 'net_stack';
export type WellSectionDatumMode = 'structural' | 'flattened-top' | 'flattened-fwl' | 'md';

export const WELL_SECTION_QAQC_LENSES: ReadonlyArray<{
	id: WellSectionQaqcLens;
	label: string;
	shortLabel: string;
	description: string;
}> = [
	{
		id: 'env_corr',
		label: 'Env Corr',
		shortLabel: 'Env',
		description: 'Raw vs *_ENV_CORR with QC_STATUS / ENV_QC_REASON cause ribbon'
	},
	{
		id: 'env_delta',
		label: 'Env Δ Shift',
		shortLabel: 'Δ Env',
		description: 'Zero-centered *_CORR_DELTA shift with tolerance bands and QC_STATUS ribbon'
	},
	{
		id: 'norm',
		label: 'Normalized',
		shortLabel: 'Norm',
		description: 'Raw vs *_NORM stratigraphic normalization overlay'
	},
	{
		id: 'bh_recon',
		label: 'BH Recon',
		shortLabel: 'Recon',
		description: 'Raw vs badhole-reconstructed RHOB_DEN_CORR / NPHI_NEU_CORR / DTC_CORR'
	},
	{
		id: 'imputation',
		label: 'Imputation',
		shortLabel: 'Imp',
		description: 'Raw vs gap-filled *_IMP with cyan *_IMP_FLAG ribbon'
	},
	{
		id: 'badhole_causes',
		label: 'BH Causes',
		shortLabel: 'BH Why',
		description: 'Multi-cause badhole ribbon (CALI Washout, High |DRHO|, Rugosity, Standoff)'
	},
	{
		id: 'net_stack',
		label: 'Net Stack',
		shortLabel: 'Stack',
		description: 'Raw *_ORI vs active Upstream Log Inputs conditioning stack'
	}
];

export const BADHOLE_CAUSE_BITS: ReadonlyArray<{ bit: number; label: string; color: string }> = [
	{ bit: 1, label: 'CALI Washout', color: '#DC2626' },
	{ bit: 2, label: 'High |DRHO|', color: '#EA580C' },
	{ bit: 4, label: 'Rugosity', color: '#9333EA' },
	{ bit: 8, label: 'RHOB/NPHI Standoff', color: '#CA8A04' }
];

export function decodeBadholeCauses(mask: number | null | undefined): string {
	if (typeof mask !== 'number' || !Number.isFinite(mask) || mask <= 0) return 'Clean';
	const intMask = Math.trunc(mask);
	const labels: string[] = [];
	for (const item of BADHOLE_CAUSE_BITS) {
		if ((intMask & item.bit) !== 0) labels.push(item.label);
	}
	return labels.length > 0 ? labels.join(', ') : 'Badhole';
}

export function qaqcDeltaToleranceForCurve(curveName: string): {
	tol: number;
	range: number;
	unit: string;
} {
	const c = curveName.toUpperCase();
	if (c.includes('RHOB') || c.includes('DEN')) return { tol: 0.06, range: 0.2, unit: 'g/cc' };
	if (c.includes('NPHI') || c.includes('NEU')) return { tol: 0.04, range: 0.15, unit: 'v/v' };
	if (c.includes('RT') || c.includes('RES')) return { tol: 0.25, range: 1.0, unit: 'dec' };
	if (c.includes('DT')) return { tol: 10.0, range: 35.0, unit: 'us/ft' };
	if (c.includes('PEF')) return { tol: 0.5, range: 2.0, unit: 'b/e' };
	return { tol: 15.0, range: 50.0, unit: 'gAPI' };
}
export type WellSectionZoneDisplayMode = 'context' | 'isolated';
export type WellSectionRhobScale = '1.95-2.95' | '1.85-2.85';
export type WellSectionSpacingMode = 'equal' | 'proportional';
export type WellSectionExportScale = 'screen' | 'detailed' | '1:2500' | '1:5000';
export type WellSectionSortMode =
	| 'crest-tvd'
	| 'fault-block'
	| 'chronological'
	| 'spatial-we'
	| 'spatial-ns'
	| 'project'
	| 'custom';

export const DEFAULT_SECTION_WELL_CAP = 5;
const STORAGE_PREFIX = 'quick_pp:mw-section-wells:v1:';

export interface WellSectionTop {
	name: string;
	depth: number;
	tvd: number | null;
	base_depth?: number | null;
	base_tvd?: number | null;
	fault_block?: string | null;
	pressure_system?: string | null;
}

export interface WellSectionContact {
	type: string;
	name: string;
	depth: number;
	tvd: number | null;
}

export interface WellSectionPerf {
	name: string;
	top: number;
	bottom: number;
	top_tvd: number | null;
	bottom_tvd: number | null;
	description?: string | null;
}

export interface WellSectionCoreMarker {
	sample: string;
	depth: number;
	tvd: number | null;
	cpore: number | null;
	cperm: number | null;
}

export interface WellSectionPressureMarker {
	depth: number;
	tvd: number | null;
	pressure: number | null;
	mobility: number | null;
	fluid_type: string | null;
	test_quality: string | null;
}

export interface WellSectionWellData {
	well_name: string;
	has_tvd?: boolean;
	raw_row_count?: number;
	returned_row_count?: number;
	is_downsampled?: boolean;
	spud_date?: string | null;
	log_date?: string | null;
	well_date?: string | null;
	well_date_source?: 'spud' | 'log' | null;
	well_date_iso?: string | null;
	surface_x?: number | null;
	surface_y?: number | null;
	min_md?: number;
	max_md?: number;
	min_tvd: number | null;
	max_tvd: number | null;
	top_reservoir_md?: number | null;
	top_reservoir_tvd: number | null;
	cum_hcpv: number;
	avg_phi?: number | null;
	cum_kh?: number | null;
	badhole_pct?: number | null;
	contacts: WellSectionContact[];
	tops: WellSectionTop[];
	perforations?: WellSectionPerf[];
	core_samples?: WellSectionCoreMarker[];
	pressure_tests?: WellSectionPressureMarker[];
	depths: (number | null)[];
	tvd: (number | null)[];
	tvdss?: (number | null)[];
	zones: string[];
	gr?: (number | null)[];
	vclay?: (number | null)[];
	vcoal?: (number | null)[];
	nphi?: (number | null)[];
	rhob?: (number | null)[];
	rt?: (number | null)[];
	badhole?: number[];
	qaqc_curve?: string;
	qaqc_lens?: WellSectionQaqcLens;
	qaqc_cond_curve?: string | null;
	qaqc_raw?: (number | null)[];
	qaqc_norm?: (number | null)[];
	qaqc_cond?: (number | null)[];
	qaqc_delta?: (number | null)[];
	qaqc_status?: number[];
	qaqc_reason_mask?: number[];
	qaqc_conf?: (number | null)[];
	qaqc_sigma?: (number | null)[];
	phi?: (number | null)[];
	phit?: (number | null)[];
	sw?: (number | null)[];
	swt?: (number | null)[];
	shf?: (number | null)[];
	bvo?: (number | null)[];
	bvg?: (number | null)[];
	bvo_pure?: (number | null)[];
	bvoh?: (number | null)[];
	perm?: (number | null)[];
	perm_trans?: (number | null)[];
	rock_flag?: (number | null)[];
	net_res?: number[];
	net_pay?: number[];
	gas_flag?: number[];
	oil_flag?: number[];
	fluid_flag?: number[];
}

export interface WellSectionResult {
	project_id: number;
	preset?: WellSectionPreset;
	basis?: 'total' | 'effective';
	phi_curve?: 'PHIT' | 'PHIE';
	sw_curve?: 'SWT' | 'SWE';
	min_md?: number;
	max_md?: number;
	min_tvd: number;
	max_tvd: number;
	available_zones: string[];
	skipped_no_tvd_wells?: string[];
	wells: WellSectionWellData[];
}

export interface WellSummaryLike {
	name: string;
	survey_count?: number;
	curves?: string[];
	available_curves?: string[];
	core_sample_count?: number;
	core_samples_count?: number;
	formation_top_count?: number;
	formation_tops_count?: number;
	zones?: string[];
}

export interface WellZoneInterval {
	zone: string;
	top: number;
	base: number;
	fault_block?: string | null;
	pressure_system?: string | null;
}

export interface WellDatumResolution {
	offset: number | null;
	missingDatum: boolean;
	reason: string | null;
}

export interface CorrelationLink {
	zoneName: string;
	leftWellIdx: number;
	rightWellIdx: number;
	yLeft: number;
	yRight: number;
	color: string;
}

export interface CorrelationPolygon {
	zoneName: string;
	leftWellIdx: number;
	rightWellIdx: number;
	topLeft: number;
	botLeft: number;
	topRight: number;
	botRight: number;
	fillColor: string;
}

export interface FaultBlockSpan {
	label: string;
	isUnassigned: boolean;
	startIdx: number;
	endIdx: number;
	wellCount: number;
}

export const PRESET_META: Record<
	WellSectionPreset,
	{
		label: string;
		shortLabel: string;
		description: string;
		minWellWidthPx: number;
	}
> = {
	geological: {
		label: 'Geological Correlation',
		shortLabel: 'Geological',
		description: 'GR / VCLAY / Coal + NPHI-RHOB crossover & formation top correlation lines',
		minWellWidthPx: 148
	},
	qaqc: {
		label: 'QAQC Normalization',
		shortLabel: 'QAQC',
		description: 'Raw vs normalized active curve overlay + badhole flag strip',
		minWellWidthPx: 138
	},
	reservoir: {
		label: 'Reservoir Quality & RT',
		shortLabel: 'Res Quality',
		description: 'Porosity + Core plugs · DRT / Rock Flag strip · Permeability + CPERM',
		minWellWidthPx: 176
	},
	fluid: {
		label: 'Fluid & SHF Correlation',
		shortLabel: 'Fluid & SHF',
		description: 'GR/Coal · Resistivity (RT) · BVG/BVO/SHF + Contacts, Perfs & MDT',
		minWellWidthPx: 168
	},
	composite: {
		label: 'Composite Quick-Look',
		shortLabel: 'Composite',
		description: 'GR/Litho · RT · Porosity/DRT · Fluid/SHF combined section',
		minWellWidthPx: 236
	}
};

/** Distinct, colorblind-friendly palette for DRT / Rock Flags (1..12) */
export const ROCK_TYPE_COLORS: Record<number, string> = {
	0: '#94A3B8',
	1: '#1D4ED8',
	2: '#0284C7',
	3: '#0D9488',
	4: '#16A34A',
	5: '#84CC16',
	6: '#EAB308',
	7: '#F97316',
	8: '#EF4444',
	9: '#DB2777',
	10: '#9333EA',
	11: '#6366F1',
	12: '#475569'
};

export function rockTypeColor(rt: number | null | undefined): string {
	if (rt === null || rt === undefined || !Number.isFinite(rt)) return '#CBD5E1';
	const key = Math.abs(Math.round(rt)) % 13;
	return ROCK_TYPE_COLORS[key] ?? '#64748B';
}

const ZONE_PALETTE = [
	'#0284C7',
	'#059669',
	'#D97706',
	'#7C3AED',
	'#DC2626',
	'#0891B2',
	'#65A30D',
	'#EA580C',
	'#4F46E5',
	'#BE185D'
];

export function zoneCorrelationColor(zoneName: string): string {
	let hash = 0;
	const s = zoneName.trim().toUpperCase();
	for (let i = 0; i < s.length; i++) {
		hash = (hash * 31 + s.charCodeAt(i)) | 0;
	}
	return ZONE_PALETTE[Math.abs(hash) % ZONE_PALETTE.length];
}

export function hexToRgba(hex: string, alpha: number): string {
	const cleaned = hex.replace('#', '');
	if (cleaned.length !== 6) return `rgba(100,116,139,${alpha})`;
	const r = parseInt(cleaned.slice(0, 2), 16);
	const g = parseInt(cleaned.slice(2, 4), 16);
	const b = parseInt(cleaned.slice(4, 6), 16);
	return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Map a Multi-Well workflow step to its industry-standard default section preset. */
export function presetForMultiWellStep(step: string): WellSectionPreset {
	switch (step) {
		case 'inventory':
			return 'geological';
		case 'qaqc':
			return 'qaqc';
		case 'rock-typing':
		case 'perm-transform':
		case 'rt-classifier':
		case 'ml-training':
			return 'reservoir';
		case 'shf':
		case 'swirr-corr':
			return 'fluid';
		default:
			return 'fluid';
	}
}

/** Read recently saved section display wells for a project from storage (browser-safe). */
export function loadSavedSectionWells(
	projectId: string | number | null | undefined,
	storage?: Pick<Storage, 'getItem'> | null
): string[] | null {
	if (!projectId) return null;
	const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
	if (!store) return null;
	try {
		const raw = store.getItem(`${STORAGE_PREFIX}${String(projectId)}`);
		if (!raw) return null;
		const parsed = JSON.parse(raw);
		if (!Array.isArray(parsed)) return null;
		const clean = parsed.map((v) => String(v || '').trim()).filter(Boolean);
		return clean.length > 0 ? Array.from(new Set(clean)) : null;
	} catch {
		return null;
	}
}

/** Persist the user's explicit section display well selection for a project. */
export function saveSectionWells(
	projectId: string | number | null | undefined,
	wellNames: string[],
	storage?: Pick<Storage, 'setItem'> | null
): void {
	if (!projectId) return;
	const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
	if (!store) return;
	try {
		const clean = Array.from(new Set(wellNames.map((w) => String(w || '').trim()).filter(Boolean)));
		store.setItem(`${STORAGE_PREFIX}${String(projectId)}`, JSON.stringify(clean));
	} catch {
		// Ignore quota / private-mode storage errors
	}
}

function scoreWellForDefaultSection(w: WellSummaryLike): number {
	let score = 0;
	const curves = new Set((w.curves ?? w.available_curves ?? []).map((c) => c.toUpperCase()));
	const hasTvd =
		(w.survey_count ?? 0) >= 2 ||
		curves.has('TVD') ||
		curves.has('TVDSS') ||
		curves.has('TVD_SS');
	if (hasTvd) score += 100;
	if (curves.has('PHIT') || curves.has('PHIE')) score += 30;
	if (curves.has('SWT') || curves.has('SWE')) score += 25;
	if (curves.has('PERM_TRANS') || curves.has('PERM')) score += 15;
	if (curves.has('SHF')) score += 15;
	if (curves.has('GR') || curves.has('VCLAY')) score += 10;
	if ((w.core_sample_count ?? w.core_samples_count ?? 0) > 0) score += 20;
	if ((w.formation_top_count ?? w.formation_tops_count ?? w.zones?.length ?? 0) > 0) score += 15;
	return score;
}

/**
 * Resolve which wells should be displayed in the multi-well section viewport:
 * 1. If the user previously selected wells for this project (and at least one exists in `availableWells`),
 *    strictly honor that saved selection (preserving order).
 * 2. Otherwise, pick up to `cap` (default 5) highest-value wells so initial loading stays fast & immediate.
 */
export function resolveInitialSectionWells(
	availableWells: WellSummaryLike[],
	savedWells: string[] | null,
	cap: number = DEFAULT_SECTION_WELL_CAP
): string[] {
	if (!availableWells.length) return [];
	const availableSet = new Set(availableWells.map((w) => w.name));

	if (savedWells && savedWells.length > 0) {
		const validSaved = savedWells.filter((name) => availableSet.has(name));
		if (validSaved.length > 0) {
			return validSaved;
		}
	}

	const effectiveCap = Math.max(1, cap);
	if (availableWells.length <= effectiveCap) {
		return availableWells.map((w) => w.name);
	}

	const ranked = [...availableWells].sort((a, b) => {
		const diff = scoreWellForDefaultSection(b) - scoreWellForDefaultSection(a);
		if (diff !== 0) return diff;
		return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
	});

	return ranked.slice(0, effectiveCap).map((w) => w.name);
}

/** Determine whether a well actually has usable TVDSS depth values. */
export function wellHasUsableTvd(w: WellSectionWellData): boolean {
	if (w.has_tvd === false) return false;
	if (w.has_tvd === true) return true;
	let count = 0;
	for (let i = 0; i < (w.tvd?.length ?? 0); i++) {
		const v = w.tvd[i];
		if (typeof v === 'number' && Number.isFinite(v)) {
			count++;
			if (count >= 2) return true;
		}
	}
	return false;
}

/**
 * Resolve explicit [top, base] intervals for the selected zones in a single well.
 * Unlike bounding-box approaches, non-contiguous zones stay distinct intervals so
 * intervening unselected formations never leak into metrics or isolated curves.
 */
export function resolveWellZoneIntervals(
	w: WellSectionWellData,
	selectedZones: string[],
	useTvd: boolean,
	selectedBlocks: string[] = [],
	selectedPressureSystems: string[] = []
): WellZoneInterval[] {
	const zoneSet =
		selectedZones.length > 0
			? new Set(selectedZones.map((z) => z.trim().toUpperCase()).filter(Boolean))
			: null;
	const hasBlockSys = selectedBlocks.length > 0 || selectedPressureSystems.length > 0;
	if (!zoneSet && !hasBlockSys) return [];

	const intervals: WellZoneInterval[] = [];
	const maxAxis = useTvd ? (w.max_tvd ?? null) : (w.max_md ?? null);

	if (w.tops && w.tops.length > 0) {
		const sorted = [...w.tops]
			.filter((t) => {
				const d = useTvd ? t.tvd : t.depth;
				return typeof d === 'number' && Number.isFinite(d);
			})
			.sort((a, b) => ((useTvd ? a.tvd! : a.depth) - (useTvd ? b.tvd! : b.depth)));

		for (let i = 0; i < sorted.length; i++) {
			const top = sorted[i];
			const nameUp = top.name.trim().toUpperCase();
			if (zoneSet && !zoneSet.has(nameUp)) continue;
			if (
				hasBlockSys &&
				!matchesBlockSystem(top, selectedBlocks, selectedPressureSystems)
			) {
				continue;
			}
			const startD = (useTvd ? top.tvd : top.depth) as number;
			let endD: number | null = useTvd ? (top.base_tvd ?? null) : (top.base_depth ?? null);
			if (endD === null || !Number.isFinite(endD) || endD <= startD) {
				const nextTop = sorted.find((nt, idx) => {
					if (idx <= i) return false;
					const nd = (useTvd ? nt.tvd : nt.depth) as number;
					return nd > startD + 0.1;
				});
				endD = nextTop ? ((useTvd ? nextTop.tvd : nextTop.depth) as number) : maxAxis;
			}
			if (endD === null || !Number.isFinite(endD) || endD <= startD) {
				endD = startD + 50;
			}
			intervals.push({
				zone: top.name,
				top: startD,
				base: endD,
				fault_block: top.fault_block ?? null,
				pressure_system: top.pressure_system ?? null
			});
		}
	}

	// Fallback to sample-level ZONES column runs if formation tops didn't cover the zone(s)
	if (intervals.length === 0 && zoneSet && !hasBlockSys) {
		const axisArr = useTvd ? w.tvd : w.depths;
		const zArr = w.zones ?? [];
		let curZone: string | null = null;
		let curStart = 0;
		let curEnd = 0;

		const flush = () => {
			if (curZone !== null && curEnd >= curStart) {
				intervals.push({ zone: curZone, top: curStart, base: curEnd });
			}
			curZone = null;
		};

		for (let i = 0; i < axisArr.length; i++) {
			const d = axisArr[i];
			const z = zArr[i];
			if (d === null || !Number.isFinite(d)) continue;
			const zUp = (z ?? '').trim().toUpperCase();
			if (z && zoneSet.has(zUp)) {
				if (curZone !== null && curZone.toUpperCase() === zUp) {
					curEnd = d;
				} else {
					flush();
					curZone = z;
					curStart = d;
					curEnd = d;
				}
			} else {
				flush();
			}
		}
		flush();
	}

	return intervals.sort((a, b) => a.top - b.top);
}

/** Check if depth `d` falls inside any explicit zone interval (with tiny tolerance). */
export function isDepthInIntervals(
	d: number,
	intervals: WellZoneInterval[],
	tolerance: number = 0.05
): boolean {
	for (let i = 0; i < intervals.length; i++) {
		if (d >= intervals[i].top - tolerance && d <= intervals[i].base + tolerance) {
			return true;
		}
	}
	return false;
}

/**
 * Resolve per-well datum shift honestly.
 * Never silently substitutes an unrelated depth when a well misses the flattening datum!
 */
export function resolveWellDatumOffset(
	w: WellSectionWellData,
	datumMode: WellSectionDatumMode,
	flattenTopName: string,
	wellFwl: number | null,
	useTvd: boolean
): WellDatumResolution {
	if (datumMode === 'md') {
		return { offset: 0, missingDatum: false, reason: null };
	}
	if (datumMode === 'structural') {
		if (!wellHasUsableTvd(w)) {
			return { offset: null, missingDatum: true, reason: 'No TVDSS' };
		}
		return { offset: 0, missingDatum: false, reason: null };
	}
	if (datumMode === 'flattened-top') {
		const targetUp = flattenTopName.trim().toUpperCase();
		if (!targetUp) {
			return { offset: null, missingDatum: true, reason: 'Select datum top' };
		}
		const matched = (w.tops ?? []).find((t) => t.name.trim().toUpperCase() === targetUp);
		const d = matched ? (useTvd ? matched.tvd : matched.depth) : null;
		if (d === null || !Number.isFinite(d)) {
			return { offset: null, missingDatum: true, reason: `No ${flattenTopName}` };
		}
		return { offset: d, missingDatum: false, reason: null };
	}
	// flattened-fwl
	if (!wellHasUsableTvd(w)) {
		return { offset: null, missingDatum: true, reason: 'No TVDSS' };
	}
	const fwlContact = (w.contacts ?? []).find(
		(c) => ['FWL', 'OWC', 'GWC'].includes(c.type.toUpperCase()) && c.tvd !== null && Number.isFinite(c.tvd)
	);
	const effFwl = fwlContact?.tvd ?? wellFwl;
	if (effFwl === null || !Number.isFinite(effFwl)) {
		return { offset: null, missingDatum: true, reason: 'No FWL' };
	}
	return { offset: effFwl, missingDatum: false, reason: null };
}

export function getWellPrimaryBlock(w: WellSectionWellData): string | null {
	for (const t of w.tops ?? []) {
		if (t.fault_block && t.fault_block.trim()) {
			return t.fault_block.trim();
		}
	}
	return null;
}

export function computeFaultBlockSpans(orderedWells: WellSectionWellData[]): FaultBlockSpan[] {
	const hasAnyBlock = orderedWells.some((w) => getWellPrimaryBlock(w) !== null);
	if (!hasAnyBlock || orderedWells.length === 0) return [];
	const spans: FaultBlockSpan[] = [];
	for (let i = 0; i < orderedWells.length; i++) {
		const rawBlk = getWellPrimaryBlock(orderedWells[i]);
		const label = rawBlk ?? 'Unassigned';
		const prev = spans[spans.length - 1];
		if (prev && prev.label.toUpperCase() === label.toUpperCase()) {
			prev.endIdx = i;
			prev.wellCount++;
		} else {
			spans.push({
				label,
				isUnassigned: rawBlk === null,
				startIdx: i,
				endIdx: i,
				wellCount: 1
			});
		}
	}
	return spans;
}

/**
 * Build inter-well formation top correlation links and stratigraphic polygon fills
 * between adjacent wells, breaking correlation lines cleanly across sealing fault blocks.
 */
export function buildCorrelationGeometry(
	orderedWells: WellSectionWellData[],
	datumOffsets: Map<string, WellDatumResolution>,
	useTvd: boolean,
	breakAcrossFaultBlocks: boolean = true,
	activeZoneSet: Set<string> | null = null
): {
	links: CorrelationLink[];
	polygons: CorrelationPolygon[];
	faultBreakAfterIndices: number[];
} {
	const links: CorrelationLink[] = [];
	const polygons: CorrelationPolygon[] = [];
	const faultBreakAfterIndices: number[] = [];

	const activeUpper = activeZoneSet
		? new Set(Array.from(activeZoneSet).map((z) => z.trim().toUpperCase()))
		: null;

	for (let i = 0; i < orderedWells.length - 1; i++) {
		const wL = orderedWells[i];
		const wR = orderedWells[i + 1];
		const dL = datumOffsets.get(wL.well_name);
		const dR = datumOffsets.get(wR.well_name);
		if (!dL || !dR || dL.missingDatum || dR.missingDatum || dL.offset === null || dR.offset === null) {
			continue;
		}

		const blkL = getWellPrimaryBlock(wL)?.toUpperCase() ?? null;
		const blkR = getWellPrimaryBlock(wR)?.toUpperCase() ?? null;
		if (breakAcrossFaultBlocks && blkL && blkR && blkL !== blkR) {
			faultBreakAfterIndices.push(i);
			continue;
		}

		const getSortedTops = (w: WellSectionWellData, offset: number) =>
			[...(w.tops ?? [])]
				.map((t) => {
					const rawD = useTvd ? t.tvd : t.depth;
					if (rawD === null || !Number.isFinite(rawD)) return null;
					return {
						name: t.name,
						key: t.name.trim().toUpperCase(),
						y: rawD - offset,
						fault_block: t.fault_block?.trim().toUpperCase() ?? null
					};
				})
				.filter((x): x is NonNullable<typeof x> => x !== null)
				.sort((a, b) => a.y - b.y);

		const topsL = getSortedTops(wL, dL.offset);
		const topsR = getSortedTops(wR, dR.offset);
		const mapR = new Map<string, (typeof topsR)[number]>();
		for (const tr of topsR) {
			if (!mapR.has(tr.key)) mapR.set(tr.key, tr);
		}

		const matchedPairs: Array<{ name: string; key: string; yL: number; yR: number; color: string }> = [];
		const seenKeys = new Set<string>();
		for (const tl of topsL) {
			if (seenKeys.has(tl.key)) continue;
			const tr = mapR.get(tl.key);
			if (!tr) continue;
			if (
				breakAcrossFaultBlocks &&
				tl.fault_block &&
				tr.fault_block &&
				tl.fault_block !== tr.fault_block
			) {
				continue;
			}
			seenKeys.add(tl.key);
			const color = zoneCorrelationColor(tl.name);
			links.push({
				zoneName: tl.name,
				leftWellIdx: i,
				rightWellIdx: i + 1,
				yLeft: tl.y,
				yRight: tr.y,
				color
			});
			matchedPairs.push({ name: tl.name, key: tl.key, yL: tl.y, yR: tr.y, color });
		}

		// Build pale stratigraphic polygon bands between consecutive matched tops
		for (let p = 0; p < matchedPairs.length - 1; p++) {
			const topPair = matchedPairs[p];
			const botPair = matchedPairs[p + 1];
			if (botPair.yL <= topPair.yL || botPair.yR <= topPair.yR) continue;
			const isHighlighted = !activeUpper || activeUpper.has(topPair.key);
			polygons.push({
				zoneName: topPair.name,
				leftWellIdx: i,
				rightWellIdx: i + 1,
				topLeft: topPair.yL,
				botLeft: botPair.yL,
				topRight: topPair.yR,
				botRight: botPair.yR,
				fillColor: hexToRgba(topPair.color, isHighlighted ? 0.085 : 0.025)
			});
		}
	}

	return { links, polygons, faultBreakAfterIndices };
}

/** Map a linear value onto [x0, x0 + width], clamped optionally. */
export function mapLinearX(
	val: number,
	minVal: number,
	maxVal: number,
	x0: number,
	width: number,
	clamp: boolean = true
): number {
	const span = maxVal - minVal;
	if (!Number.isFinite(span) || Math.abs(span) < 1e-12) return x0;
	let frac = (val - minVal) / span;
	if (clamp) frac = Math.max(0, Math.min(1, frac));
	return x0 + frac * width;
}

/** Map a positive logarithmic value (e.g. RT 0.2..2000 or PERM 0.01..10000) onto [x0, x0 + width]. */
export function mapLogX(
	val: number,
	minVal: number,
	maxVal: number,
	x0: number,
	width: number,
	clamp: boolean = true
): number {
	if (!Number.isFinite(val) || val <= 0) return x0;
	const logMin = Math.log10(Math.max(1e-9, minVal));
	const logMax = Math.log10(Math.max(1e-8, maxVal));
	const span = logMax - logMin;
	if (Math.abs(span) < 1e-12) return x0;
	let frac = (Math.log10(val) - logMin) / span;
	if (clamp) frac = Math.max(0, Math.min(1, frac));
	return x0 + frac * width;
}

/** Earth-tone GR shading color for fast Canvas2D lithology strip fills. */
export function grEarthFillColor(gr: number): string {
	if (gr <= 30) return 'rgba(253, 230, 138, 0.72)';
	if (gr <= 50) return 'rgba(250, 204, 21, 0.62)';
	if (gr <= 75) return 'rgba(245, 158, 11, 0.56)';
	if (gr <= 105) return 'rgba(217, 119, 6, 0.54)';
	if (gr <= 135) return 'rgba(146, 64, 14, 0.55)';
	return 'rgba(100, 116, 139, 0.58)';
}

export interface HighResSliceEntry {
	bucketKey: string;
	axis: 'tvd' | 'md';
	window: [number, number];
	well: WellSectionWellData;
}

/** True when `cachedWindow` fully encompasses `[reqLo, reqHi]` so no refetch is needed. */
export function isWindowCovered(
	reqLo: number,
	reqHi: number,
	cachedWindow: readonly [number, number],
	epsilon: number = 0.5
): boolean {
	return cachedWindow[0] <= reqLo + epsilon && cachedWindow[1] >= reqHi - epsilon;
}

/** Count finite samples in `axisArr` that fall inside `[lo, hi]`. */
export function countSamplesInWindow(
	axisArr: ReadonlyArray<number | null> | undefined,
	lo: number,
	hi: number
): number {
	if (!axisArr || axisArr.length === 0) return 0;
	let count = 0;
	for (let i = 0; i < axisArr.length; i++) {
		const v = axisArr[i];
		if (v !== null && v !== undefined && Number.isFinite(v) && v >= lo && v <= hi) {
			count++;
		}
	}
	return count;
}

/**
 * Determine which displayed wells benefit from a Tier-2 high-res viewport slice
 * and compute ±25% overscanned per-well depth windows in each well's native TVD/MD axis.
 */
export function planHighResViewportSlice(params: {
	orderedWells: WellSectionWellData[];
	datumOffsets: Map<string, WellDatumResolution>;
	yDomain: readonly [number, number];
	useTvd: boolean;
	bucketKey: string;
	existingSlices: Map<string, HighResSliceEntry>;
	minTargetPoints?: number;
	overscanFrac?: number;
}): {
	wellNames: string[];
	perWellWindows: Record<string, [number, number]>;
	axis: 'tvd' | 'md';
} {
	const {
		orderedWells,
		datumOffsets,
		yDomain,
		useTvd,
		bucketKey,
		existingSlices,
		minTargetPoints = 750,
		overscanFrac = 0.25
	} = params;
	const axis: 'tvd' | 'md' = useTvd ? 'tvd' : 'md';
	const [yMin, yMax] = yDomain;
	const visSpan = yMax - yMin;
	if (!Number.isFinite(visSpan) || visSpan <= 0) {
		return { wellNames: [], perWellWindows: {}, axis };
	}

	const wellNames: string[] = [];
	const perWellWindows: Record<string, [number, number]> = {};
	const overscanPad = Math.max(12, visSpan * overscanFrac);

	for (const w of orderedWells) {
		// Already 100% native raw resolution in Tier-1 overview
		if (!w.is_downsampled) continue;
		const dRes = datumOffsets.get(w.well_name);
		if (!dRes || dRes.missingDatum || dRes.offset === null) continue;

		const visLo = yMin + dRes.offset;
		const visHi = yMax + dRes.offset;

		// Skip wells completely outside the visible depth range
		const wMin = useTvd ? w.min_tvd : (w.min_md ?? null);
		const wMax = useTvd ? w.max_tvd : (w.max_md ?? null);
		if (wMin !== null && wMax !== null && (visHi < wMin - 10 || visLo > wMax + 10)) {
			continue;
		}
		const fullSpan = wMin !== null && wMax !== null ? Math.max(1, wMax - wMin) : Infinity;

		const targetLo = Math.round((visLo - overscanPad) * 100) / 100;
		const targetHi = Math.round((visHi + overscanPad) * 100) / 100;
		const targetSpan = Math.max(1e-6, targetHi - targetLo);

		// Check if existing Tier-2 slice already covers this viewport at adequate resolution
		const existing = existingSlices.get(w.well_name);
		if (
			existing &&
			existing.bucketKey === bucketKey &&
			existing.axis === axis &&
			isWindowCovered(visLo, visHi, existing.window)
		) {
			if (!existing.well.is_downsampled) continue;
			const sliceAxis = useTvd ? existing.well.tvd : existing.well.depths;
			if (countSamplesInWindow(sliceAxis, visLo, visHi) >= minTargetPoints) continue;
			// Avoid infinite refetch loop: only re-fetch an already-covering downsampled slice
			// when zooming in meaningfully narrows the requested window (so backend can yield higher density).
			const existingSpan = Math.max(1e-6, existing.window[1] - existing.window[0]);
			if (existingSpan <= targetSpan * 1.25) continue;
		}

		// Check if Tier-1 overview already has high enough density in this window
		const baseAxis = useTvd ? w.tvd : w.depths;
		const baseCount = countSamplesInWindow(baseAxis, visLo, visHi);
		if (baseCount >= minTargetPoints || visSpan >= fullSpan * 0.85) {
			continue;
		}

		wellNames.push(w.well_name);
		perWellWindows[w.well_name] = [targetLo, targetHi];
	}

	return { wellNames, perWellWindows, axis };
}

/**
 * Overlay a Tier-2 high-res slice onto a Tier-1 base well when the slice covers
 * the current visible depth range, preserving Tier-1 full-well bounds and KPIs.
 */
export function applyHighResSliceToWell(
	baseWell: WellSectionWellData,
	slice: HighResSliceEntry | undefined,
	bucketKey: string,
	axis: 'tvd' | 'md',
	visLo: number,
	visHi: number
): { well: WellSectionWellData; activeTier: 'native' | 'hd-slice' | 'overview' } {
	if (!baseWell.is_downsampled) {
		return { well: baseWell, activeTier: 'native' };
	}
	if (
		slice &&
		slice.bucketKey === bucketKey &&
		slice.axis === axis &&
		slice.window[1] >= visLo &&
		slice.window[0] <= visHi &&
		(slice.well.depths?.length ?? 0) > 0
	) {
		return {
			well: {
				...baseWell,
				...slice.well,
				// Preserve Tier-1 full-well structural bounds & KPIs so headers/scrollbars never jump
				min_md: baseWell.min_md,
				max_md: baseWell.max_md,
				min_tvd: baseWell.min_tvd,
				max_tvd: baseWell.max_tvd,
				top_reservoir_md: baseWell.top_reservoir_md,
				top_reservoir_tvd: baseWell.top_reservoir_tvd,
				cum_hcpv: baseWell.cum_hcpv,
				avg_phi: baseWell.avg_phi,
				cum_kh: baseWell.cum_kh,
				badhole_pct: baseWell.badhole_pct,
				tops: baseWell.tops,
				contacts: baseWell.contacts,
				perforations: baseWell.perforations,
				core_samples: baseWell.core_samples,
				pressure_tests: baseWell.pressure_tests
			},
			activeTier: slice.well.is_downsampled ? 'hd-slice' : 'native'
		};
	}
	return { well: baseWell, activeTier: 'overview' };
}

export interface RhobScaleSpec {
	id: WellSectionRhobScale;
	min: number;
	max: number;
	label: string;
	shortLabel: string;
	leftText: string;
	rightText: string;
}

/**
 * Resolve RHOB scale bounds for Neutron-Density compatible overlay:
 * - `1.95-2.95`: Limestone-compatible scale (2.71 g/cc aligns with NPHI ~0.00 v/v)
 * - `1.85-2.85`: Sandstone-compatible scale (2.65 g/cc quartz aligns with sandstone-referenced NPHI)
 */
export function rhobScaleBounds(scale: WellSectionRhobScale): RhobScaleSpec {
	if (scale === '1.85-2.85') {
		return {
			id: '1.85-2.85',
			min: 1.85,
			max: 2.85,
			label: '1.85–2.85 g/cc (Sandstone)',
			shortLabel: '1.85–2.85',
			leftText: '1.85',
			rightText: '2.85'
		};
	}
	return {
		id: '1.95-2.95',
		min: 1.95,
		max: 2.95,
		label: '1.95–2.95 g/cc (Limestone)',
		shortLabel: '1.95–2.95',
		leftText: '1.95',
		rightText: '2.95'
	};
}

export interface WellDeviationBadge {
	mdTvdRatio: number;
	approxIncDeg: number;
	label: string;
	detail: string;
}

/**
 * Estimate effective borehole deviation from logged MD vs TVD span so
 * high-angle / horizontal wells are explicitly flagged on TVDSS panels
 * (apparent TVD thickness != true stratigraphic thickness in deviated wells).
 */
export function computeWellDeviationBadge(well: WellSectionWellData): WellDeviationBadge | null {
	if (well.has_tvd === false) return null;
	const mdArr = well.depths ?? [];
	const tvdArr = well.tvd ?? [];
	let minMd = Infinity;
	let maxMd = -Infinity;
	let minTvd = Infinity;
	let maxTvd = -Infinity;

	const n = Math.min(mdArr.length, tvdArr.length);
	for (let i = 0; i < n; i++) {
		const m = mdArr[i];
		const t = tvdArr[i];
		if (m === null || t === null || !Number.isFinite(m) || !Number.isFinite(t)) continue;
		if (m < minMd) minMd = m;
		if (m > maxMd) maxMd = m;
		if (t < minTvd) minTvd = t;
		if (t > maxTvd) maxTvd = t;
	}

	if (!Number.isFinite(minMd) || !Number.isFinite(minTvd)) {
		if (
			typeof well.min_md === 'number' &&
			typeof well.max_md === 'number' &&
			typeof well.min_tvd === 'number' &&
			typeof well.max_tvd === 'number'
		) {
			minMd = well.min_md;
			maxMd = well.max_md;
			minTvd = well.min_tvd;
			maxTvd = well.max_tvd;
		} else {
			return null;
		}
	}

	const dMd = maxMd - minMd;
	const dTvd = maxTvd - minTvd;
	if (!Number.isFinite(dMd) || !Number.isFinite(dTvd) || dMd <= 5 || dTvd <= 1) return null;

	const ratio = dMd / dTvd;
	// Ratio >= 1.08 corresponds to ~22+ deg average inclination
	if (ratio < 1.08) return null;

	const cosInc = Math.max(0, Math.min(1, 1 / ratio));
	const approxIncDeg = Math.round((Math.acos(cosInc) * 180) / Math.PI);
	const isHz = ratio >= 2.2 || approxIncDeg >= 63;
	return {
		mdTvdRatio: Math.round(ratio * 100) / 100,
		approxIncDeg,
		label: isHz ? `HZ ~${approxIncDeg}°` : `DEV ${approxIncDeg}°`,
		detail: `Deviated trajectory (ΔMD/ΔTVD = ${ratio.toFixed(2)}×, avg ~${approxIncDeg}°). Apparent TVD thickness differs from MD.`
	};
}

export interface InterWellGapSpec {
	leftIdx: number;
	rightIdx: number;
	gutterPx: number;
	distanceMeters: number | null;
	distanceLabel: string | null;
}

export function formatDistanceLabel(distMeters: number | null, depthUnit: 'm' | 'ft' = 'm'): string | null {
	if (distMeters === null || !Number.isFinite(distMeters) || distMeters < 0) return null;
	if (depthUnit === 'ft') {
		const ft = distMeters * 3.280839895;
		if (ft >= 5280) return `${(ft / 5280).toFixed(2)} mi`;
		return `${Math.round(ft)} ft`;
	}
	if (distMeters >= 1000) return `${(distMeters / 1000).toFixed(2)} km`;
	return `${Math.round(distMeters)} m`;
}

/**
 * Compute per-gutter pixel widths and surface XY inter-well distances.
 * In `proportional` mode, gutters scale linearly with Euclidean XY distance
 * clamped within `[minGutterPx, maxGutterPx]` so distant wells stay readable.
 */
export function computeInterWellGaps(
	wells: ReadonlyArray<Pick<WellSectionWellData, 'surface_x' | 'surface_y'>>,
	mode: WellSectionSpacingMode,
	baseGutterPx: number = 32,
	depthUnit: 'm' | 'ft' = 'm',
	minGutterPx: number = 24,
	maxGutterPx: number = 148
): {
	gaps: InterWellGapSpec[];
	totalDistanceMeters: number | null;
	hasAnyDistance: boolean;
} {
	const gaps: InterWellGapSpec[] = [];
	const validDists: number[] = [];

	for (let i = 0; i < wells.length - 1; i++) {
		const a = wells[i];
		const b = wells[i + 1];
		const hasXY =
			typeof a.surface_x === 'number' &&
			Number.isFinite(a.surface_x) &&
			typeof a.surface_y === 'number' &&
			Number.isFinite(a.surface_y) &&
			typeof b.surface_x === 'number' &&
			Number.isFinite(b.surface_x) &&
			typeof b.surface_y === 'number' &&
			Number.isFinite(b.surface_y);
		const dist = hasXY
			? Math.hypot((b.surface_x as number) - (a.surface_x as number), (b.surface_y as number) - (a.surface_y as number))
			: null;
		if (dist !== null) validDists.push(dist);
		gaps.push({
			leftIdx: i,
			rightIdx: i + 1,
			gutterPx: baseGutterPx,
			distanceMeters: dist,
			distanceLabel: formatDistanceLabel(dist, depthUnit)
		});
	}

	const hasAnyDistance = validDists.length > 0;
	const totalDistanceMeters = hasAnyDistance ? validDists.reduce((s, d) => s + d, 0) : null;

	if (mode === 'proportional' && hasAnyDistance) {
		const maxDist = Math.max(...validDists, 1);
		for (const g of gaps) {
			if (g.distanceMeters !== null) {
				const frac = g.distanceMeters / maxDist;
				g.gutterPx = Math.round(minGutterPx + frac * (maxGutterPx - minGutterPx));
			} else {
				g.gutterPx = baseGutterPx;
			}
		}
	}

	return { gaps, totalDistanceMeters, hasAnyDistance };
}

export interface TopLabelLayoutInput {
	id: string;
	yPx: number;
	label: string;
	color: string;
}

export interface TopLabelLayoutItem extends TopLabelLayoutInput {
	labelYPx: number;
	needsLeader: boolean;
}

/**
 * Greedy anti-collision vertical label solver for crowded formation tops.
 * Preserves top-to-bottom stratigraphic order while enforcing at least `minGapPx`
 * separation and keeping all labels within `[yMinPx, yMaxPx]`.
 */
export function layoutDeconflictedTopLabels(
	items: ReadonlyArray<TopLabelLayoutInput>,
	minGapPx: number = 10.5,
	yMinPx: number = 14,
	yMaxPx: number = 1000
): TopLabelLayoutItem[] {
	if (items.length === 0) return [];
	const sorted = [...items].sort((a, b) => a.yPx - b.yPx);
	const ys = sorted.map((it) => Math.max(yMinPx, Math.min(yMaxPx, it.yPx)));

	// Forward pass: push overlapping labels downward
	for (let i = 1; i < ys.length; i++) {
		if (ys[i] < ys[i - 1] + minGapPx) {
			ys[i] = ys[i - 1] + minGapPx;
		}
	}

	// Backward pass: if bottom overflowed yMaxPx, pull upward without violating order
	if (ys[ys.length - 1] > yMaxPx) {
		ys[ys.length - 1] = yMaxPx;
		for (let i = ys.length - 2; i >= 0; i--) {
			if (ys[i] > ys[i + 1] - minGapPx) {
				ys[i] = ys[i + 1] - minGapPx;
			}
		}
	}

	// Final clamp to [yMinPx, yMaxPx]
	for (let i = 0; i < ys.length; i++) {
		ys[i] = Math.max(yMinPx, Math.min(yMaxPx, ys[i]));
	}

	return sorted.map((it, i) => ({
		...it,
		labelYPx: ys[i],
		needsLeader: Math.abs(ys[i] - it.yPx) >= 2.5
	}));
}

export interface FluidContactSpan {
	type: 'FWL' | 'GOC';
	startWellIdx: number;
	endWellIdx: number;
	depthVal: number;
	rawTvd: number;
	color: string;
}

/**
 * Group adjacent wells sharing the same effective FWL/GOC (within `tolMeters`)
 * into continuous compartment-wide horizontal spans, breaking cleanly at
 * sealing fault-block dividers (`faultBreakAfterIndices`).
 */
export function buildFluidContactSpans(
	orderedWells: ReadonlyArray<WellSectionWellData>,
	datumOffsets: Map<string, WellDatumResolution>,
	wellFwlMap: Map<string, number | null>,
	wellGocMap: Map<string, number | null>,
	faultBreakAfterIndices: ReadonlyArray<number>,
	useTvd: boolean,
	tolMeters: number = 0.5
): FluidContactSpan[] {
	if (!useTvd || orderedWells.length === 0) return [];
	const breakSet = new Set(faultBreakAfterIndices);
	const spans: FluidContactSpan[] = [];

	const collect = (
		type: 'FWL' | 'GOC',
		valueMap: Map<string, number | null>,
		color: string
	) => {
		let cur: FluidContactSpan | null = null;
		for (let i = 0; i < orderedWells.length; i++) {
			const w = orderedWells[i];
			const dRes = datumOffsets.get(w.well_name);
			const raw = valueMap.get(w.well_name) ?? null;
			const valid =
				w.has_tvd !== false &&
				dRes !== undefined &&
				!dRes.missingDatum &&
				dRes.offset !== null &&
				raw !== null &&
				Number.isFinite(raw);

			if (!valid) {
				if (cur) {
					spans.push(cur);
					cur = null;
				}
				continue;
			}

			const yVal = (raw as number) - (dRes.offset as number);
			const brokenBefore = i > 0 && breakSet.has(i - 1);

			if (cur && !brokenBefore && Math.abs(cur.depthVal - yVal) <= tolMeters) {
				cur.endWellIdx = i;
			} else {
				if (cur) spans.push(cur);
				cur = {
					type,
					startWellIdx: i,
					endWellIdx: i,
					depthVal: yVal,
					rawTvd: raw as number,
					color
				};
			}
		}
		if (cur) spans.push(cur);
	};

	collect('FWL', wellFwlMap, '#1D4ED8');
	collect('GOC', wellGocMap, '#DC2626');
	return spans;
}

export interface IndexMapWellPoint {
	name: string;
	px: number;
	py: number;
	inSection: boolean;
	orderIdx: number;
}

export interface SectionIndexMapGeometry {
	points: IndexMapWellPoint[];
	traversePath: Array<{ px: number; py: number; name: string }>;
	orientationLabel: string;
	scaleBarPx: number;
	scaleBarLabel: string;
}

/**
 * Compute cardinal direction (e.g. `SW → NE`, `W → E`) from start/end XY coordinates.
 */
export function computeCardinalOrientation(
	x0: number,
	y0: number,
	x1: number,
	y1: number
): string {
	const dx = x1 - x0;
	const dy = y1 - y0;
	if (!Number.isFinite(dx) || !Number.isFinite(dy) || Math.hypot(dx, dy) < 1e-3) {
		return "A → A'";
	}
	// Compass azimuth clockwise from North (Y+ = North, X+ = East)
	const az = ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
	const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
	const idxEnd = Math.round(az / 45) % 8;
	const idxStart = (idxEnd + 4) % 8;
	return `${dirs[idxStart]} → ${dirs[idxEnd]}`;
}

/**
 * Project project wells and the ordered cross-section traverse into a compact
 * mini base-map inset box (`boxW × boxH`) with an aspect-preserving scale bar.
 */
export function buildSectionIndexMapGeometry(
	allWells: ReadonlyArray<{ name: string; surface_x?: number | null; surface_y?: number | null }>,
	sectionWellNames: ReadonlyArray<string>,
	boxW: number = 148,
	boxH: number = 78,
	depthUnit: 'm' | 'ft' = 'm'
): SectionIndexMapGeometry | null {
	const valid = allWells.filter(
		(w) =>
			typeof w.surface_x === 'number' &&
			Number.isFinite(w.surface_x) &&
			typeof w.surface_y === 'number' &&
			Number.isFinite(w.surface_y)
	);
	const sectionIndexByName = new Map(sectionWellNames.map((n, i) => [n, i]));
	const sectionValid = valid.filter((w) => sectionIndexByName.has(w.name));
	if (sectionValid.length < 2) return null;

	let minX = Infinity;
	let maxX = -Infinity;
	let minY = Infinity;
	let maxY = -Infinity;
	for (const w of valid) {
		const x = w.surface_x as number;
		const y = w.surface_y as number;
		if (x < minX) minX = x;
		if (x > maxX) maxX = x;
		if (y < minY) minY = y;
		if (y > maxY) maxY = y;
	}

	const padX = 14;
	const padTop = 14;
	const padBot = 16;
	const innerW = Math.max(20, boxW - padX * 2);
	const innerH = Math.max(20, boxH - padTop - padBot);
	const spanX = Math.max(1, maxX - minX);
	const spanY = Math.max(1, maxY - minY);
	const scale = Math.min(innerW / spanX, innerH / spanY);

	const usedW = spanX * scale;
	const usedH = spanY * scale;
	const offX = padX + (innerW - usedW) / 2;
	const offY = padTop + (innerH - usedH) / 2;

	const toPx = (x: number) => offX + (x - minX) * scale;
	const toPy = (y: number) => offY + (maxY - y) * scale; // North up

	const points: IndexMapWellPoint[] = valid.map((w) => {
		const idx = sectionIndexByName.get(w.name);
		return {
			name: w.name,
			px: toPx(w.surface_x as number),
			py: toPy(w.surface_y as number),
			inSection: idx !== undefined,
			orderIdx: idx ?? -1
		};
	});

	const byName = new Map(valid.map((w) => [w.name, w]));
	const traversePath: Array<{ px: number; py: number; name: string }> = [];
	for (const wn of sectionWellNames) {
		const w = byName.get(wn);
		if (!w) continue;
		traversePath.push({
			name: wn,
			px: toPx(w.surface_x as number),
			py: toPy(w.surface_y as number)
		});
	}

	const firstW = byName.get(traversePath[0]?.name ?? '');
	const lastW = byName.get(traversePath[traversePath.length - 1]?.name ?? '');
	const orientationLabel =
		firstW && lastW
			? computeCardinalOrientation(
					firstW.surface_x as number,
					firstW.surface_y as number,
					lastW.surface_x as number,
					lastW.surface_y as number
				)
			: "A → A'";

	// Choose a clean round scale bar length (~25-40% of box width)
	const targetMeters = (innerW * 0.32) / Math.max(1e-9, scale);
	const niceSteps = [100, 200, 500, 1000, 2000, 5000, 10000, 20000];
	let barMeters = niceSteps[0];
	for (const st of niceSteps) {
		if (st <= targetMeters * 1.35) barMeters = st;
	}
	const scaleBarPx = Math.max(14, Math.min(innerW * 0.55, barMeters * scale));
	const scaleBarLabel = formatDistanceLabel(barMeters, depthUnit) ?? `${barMeters} m`;

	return {
		points,
		traversePath,
		orientationLabel,
		scaleBarPx,
		scaleBarLabel
	};
}

/**
 * Compute target export plot height (px) for a chosen vertical scale preset.
 * Uses CSS 96 px/in (3.7795 px/mm) for nominal paper ratios `1:2500` and `1:5000`.
 */
export function resolveExportPlotHeight(
	yDomainMeters: readonly [number, number],
	screenViewportHeight: number,
	scale: WellSectionExportScale
): { plotHeightPx: number; scaleLabel: string } {
	const spanM = Math.max(1, Math.abs(yDomainMeters[1] - yDomainMeters[0]));
	const pxPerMm = 96 / 25.4; // 3.7795 CSS px per mm

	if (scale === '1:2500') {
		// 1 m subsurface = 0.4 mm paper
		const rawH = Math.round(spanM * (1000 / 2500) * pxPerMm) + 24;
		return {
			plotHeightPx: Math.max(520, Math.min(3200, rawH)),
			scaleLabel: '1:2,500'
		};
	}
	if (scale === '1:5000') {
		// 1 m subsurface = 0.2 mm paper
		const rawH = Math.round(spanM * (1000 / 5000) * pxPerMm) + 24;
		return {
			plotHeightPx: Math.max(460, Math.min(2600, rawH)),
			scaleLabel: '1:5,000'
		};
	}
	if (scale === 'detailed') {
		// Auto-tall readable stretch (~1.15 px/m, clamped to [840, 2000] px)
		const rawH = Math.round(Math.max(screenViewportHeight * 1.65, spanM * 1.15));
		const clamped = Math.max(840, Math.min(2000, rawH));
		const approxDenom = Math.round((spanM * 1000 * pxPerMm) / Math.max(100, clamped - 24) / 100) * 100;
		return {
			plotHeightPx: clamped,
			scaleLabel: `Detailed (~1:${Math.max(200, approxDenom).toLocaleString()})`
		};
	}

	const screenH = Math.max(240, Math.floor(screenViewportHeight));
	const approxDenom = Math.round((spanM * 1000 * pxPerMm) / Math.max(100, screenH - 24) / 100) * 100;
	return {
		plotHeightPx: screenH,
		scaleLabel: `Screen (~1:${Math.max(200, approxDenom).toLocaleString()})`
	};
}
