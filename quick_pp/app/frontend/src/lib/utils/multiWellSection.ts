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
export type WellSectionDatumMode = 'structural' | 'flattened-top' | 'flattened-fwl' | 'md';
export type WellSectionZoneDisplayMode = 'context' | 'isolated';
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
	qaqc_raw?: (number | null)[];
	qaqc_norm?: (number | null)[];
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
		}

		// Check if Tier-1 overview already has high enough density in this window
		const baseAxis = useTvd ? w.tvd : w.depths;
		const baseCount = countSamplesInWindow(baseAxis, visLo, visHi);
		if (baseCount >= minTargetPoints || visSpan >= fullSpan * 0.85) {
			continue;
		}

		wellNames.push(w.well_name);
		perWellWindows[w.well_name] = [
			Math.round((visLo - overscanPad) * 100) / 100,
			Math.round((visHi + overscanPad) * 100) / 100
		];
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
