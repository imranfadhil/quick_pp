export type WellPlotLayerId =
	| 'dualDepth'
	| 'fptTrack'
	| 'rockFlagTrack'
	| 'mudGasTrack'
	| 'bulkVolTrack'
	| 'sp'
	| 'spectralGr'
	| 'dtc'
	| 'fluidInPore'
	| 'toc'
	| 'mobility'
	| 'sxo'
	| 'envCorr'
	| 'hcCorr'
	| 'enhancedLogs'
	| 'logBlocking'
	| 'cpiUncertainty'
	| 'tsOverlay'
	| 'contacts'
	| 'fptContacts'
	| 'coreTies'
	| 'coreGhost';

export type WellPlotLayerCategory = 'tracks' | 'curves' | 'processing' | 'markers';

export type WellPlotLayerAccent =
	| 'sky'
	| 'blue'
	| 'orange'
	| 'violet'
	| 'pink'
	| 'emerald'
	| 'amber'
	| 'rose'
	| 'indigo'
	| 'slate'
	| 'teal';

export interface WellPlotLayerDef {
	id: WellPlotLayerId;
	label: string;
	shortLabel: string;
	category: WellPlotLayerCategory;
	trackHint: string;
	description: string;
	accent: WellPlotLayerAccent;
}

export type WellPlotPresetId = 'standard' | 'qc' | 'pressure' | 'upscaling';

export interface WellPlotPresetDef {
	id: WellPlotPresetId;
	label: string;
	description: string;
	values: Record<WellPlotLayerId, boolean>;
}

export interface WellPlotQuickToggle {
	layer: WellPlotLayerDef;
	source: 'pinned' | 'context';
}

export const MAX_PINNED_LAYERS = 4;
export const DEFAULT_QUICK_TOGGLE_SLOTS = 2;
export const PINNED_LAYERS_STORAGE_KEY = 'quick_pp:well_plot_pinned_layers';

export const WELL_PLOT_CATEGORIES: ReadonlyArray<{
	id: WellPlotLayerCategory;
	label: string;
	column: 'left' | 'right';
}> = [
	{ id: 'tracks', label: 'Tracks & Depth', column: 'left' },
	{ id: 'curves', label: 'Curve Overlays', column: 'left' },
	{ id: 'processing', label: 'Corrections & Processing', column: 'right' },
	{ id: 'markers', label: 'Markers & Contacts', column: 'right' }
];

export const WELL_PLOT_LAYERS: readonly WellPlotLayerDef[] = [
	// Tracks & Depth
	{
		id: 'dualDepth',
		label: 'Dual Depth',
		shortLabel: 'Dual Depth',
		category: 'tracks',
		trackHint: 'MD + TVDSS',
		description: 'Show dual depth tracks (MD and TVDSS side-by-side)',
		accent: 'sky'
	},
	{
		id: 'fptTrack',
		label: 'FPT Pressure',
		shortLabel: 'FPT',
		category: 'tracks',
		trackHint: 'Track 6B',
		description: 'Show or hide Formation Pressure Test (FPT) track next to Permeability/Mobility',
		accent: 'blue'
	},
	{
		id: 'rockFlagTrack',
		label: 'Rock Flag',
		shortLabel: 'Rock Flag',
		category: 'tracks',
		trackHint: 'Track 7',
		description:
			'Show or hide Discrete Rock Type (ROCK_FLAG / DRT) track between Permeability and Saturation',
		accent: 'slate'
	},
	{
		id: 'mudGasTrack',
		label: 'Mud Gas',
		shortLabel: 'Mud Gas',
		category: 'tracks',
		trackHint: 'Haworth',
		description: 'Show or hide Mud Gas (Haworth 1985) fluid-type track beside Saturation',
		accent: 'orange'
	},
	{
		id: 'bulkVolTrack',
		label: 'Bulk Volumes',
		shortLabel: 'Bulk Vol',
		category: 'tracks',
		trackHint: 'Last Track',
		description:
			'Show or hide Bulk Volumes track (Bound Water, Effective Water, Residual & Movable HC; collapses to Total HC in OBM)',
		accent: 'emerald'
	},

	// Curve Overlays
	{
		id: 'sp',
		label: 'SP',
		shortLabel: 'SP',
		category: 'curves',
		trackHint: 'Track 1',
		description: 'Toggle Spontaneous Potential (SP) on Track 1',
		accent: 'violet'
	},
	{
		id: 'spectralGr',
		label: 'Spectral GR',
		shortLabel: 'SGR',
		category: 'curves',
		trackHint: 'Track 1',
		description: 'Toggle Spectral GR (POTA, THOR, URAN) on Track 1',
		accent: 'pink'
	},
	{
		id: 'dtc',
		label: 'DTC Sonic',
		shortLabel: 'DTC',
		category: 'curves',
		trackHint: 'Track 3',
		description: 'Toggle compressional sonic slowness (DTC) on Track 3',
		accent: 'emerald'
	},
	{
		id: 'fluidInPore',
		label: 'Pore Fluid Fill',
		shortLabel: 'Fluid',
		category: 'curves',
		trackHint: 'Track 4',
		description:
			'Checked: solid lithology (1 − PHIT) + pore space / fluids = 1 v/v. Unchecked: lithology matrix only (0–1 v/v).',
		accent: 'sky'
	},
	{
		id: 'toc',
		label: 'TOC / Passey',
		shortLabel: 'TOC',
		category: 'curves',
		trackHint: 'T2 & T4',
		description:
			'Toggle Total Organic Carbon (TOC) and Passey R_poro overlays on Track 4 (kerogen) and Track 2',
		accent: 'emerald'
	},
	{
		id: 'mobility',
		label: 'FPT Mobility',
		shortLabel: 'FPT mobility',
		category: 'curves',
		trackHint: 'Track 6',
		description: 'Show or hide formation pressure test mobility on Track 6',
		accent: 'pink'
	},
	{
		id: 'sxo',
		label: 'Flushed Sxo & Split',
		shortLabel: 'Sxo',
		category: 'curves',
		trackHint: 'T8 & BV',
		description:
			'Toggle flushed-zone Sxo curve and Residual (hatched) vs. Movable (solid) HC split on Saturation and Bulk Volumes tracks',
		accent: 'violet'
	},

	// Corrections & Processing
	{
		id: 'envCorr',
		label: 'Env Correction',
		shortLabel: 'Env Corr',
		category: 'processing',
		trackHint: 'GR·Rt·D·N',
		description:
			'Show or hide environmental-correction overlays on GR, resistivity, neutron, and density tracks',
		accent: 'amber'
	},
	{
		id: 'hcCorr',
		label: 'HC Correction',
		shortLabel: 'HC Corr',
		category: 'processing',
		trackHint: 'Track 3',
		description: 'Show or hide hydrocarbon-corrected neutron (NPHI_HC) and density (RHOB_HC) on Track 3',
		accent: 'rose'
	},
	{
		id: 'enhancedLogs',
		label: 'Enhanced Logs',
		shortLabel: 'Enhanced',
		category: 'processing',
		trackHint: 'GR·D·N',
		description: 'Show or hide resolution-enhanced GR, NPHI, and RHOB overlays',
		accent: 'indigo'
	},
	{
		id: 'logBlocking',
		label: 'Log Blocking',
		shortLabel: 'Blocked',
		category: 'processing',
		trackHint: 'T5·T6·T8',
		description:
			'Show or hide upscaled blocked step-logs (PHIT_BLK, PERM_BLK, SWT_BLK / SWE_BLK) on Tracks 5, 6, and 8',
		accent: 'slate'
	},
	{
		id: 'cpiUncertainty',
		label: 'CPI Uncertainty',
		shortLabel: 'Uncertainty',
		category: 'processing',
		trackHint: 'P90–P10',
		description:
			'Show or hide shaded P90–P10 petrophysical uncertainty envelopes on Porosity (Track 5) and Saturation (Track 8)',
		accent: 'indigo'
	},
	{
		id: 'tsOverlay',
		label: 'Thin-Bed (TS)',
		shortLabel: 'TS Overlay',
		category: 'processing',
		trackHint: 'Laminated',
		description: 'Show or hide Thomas-Stieber thin-bed laminated sand overlays',
		accent: 'teal'
	},

	// Markers & Contacts
	{
		id: 'contacts',
		label: 'Fluid Contacts',
		shortLabel: 'Contacts',
		category: 'markers',
		trackHint: 'GOC·OWC',
		description: 'Show or hide fluid contact marker lines across well plot tracks',
		accent: 'rose'
	},
	{
		id: 'fptContacts',
		label: 'FPT Contacts',
		shortLabel: 'FPT Contacts',
		category: 'markers',
		trackHint: 'P10–P90',
		description:
			'Show full-width FPT contact lines (GOC / OWC / GWC) and P10–P90 bands across all tracks',
		accent: 'sky'
	},
	{
		id: 'coreTies',
		label: 'Core Ties',
		shortLabel: 'Core Ties',
		category: 'markers',
		trackHint: 'T5·T6',
		description:
			'Show or hide core depth-matching tie-point vectors and draggable handles (C# / T#) on the well plot',
		accent: 'blue'
	},
	{
		id: 'coreGhost',
		label: 'Core Ghost',
		shortLabel: 'Core Ghost',
		category: 'markers',
		trackHint: 'Unshifted',
		description:
			'Overlay original unshifted core plug markers (hollow amber circles/diamonds) on Tracks 5 & 6',
		accent: 'amber'
	}
];

export const WELL_PLOT_LAYER_MAP: Record<WellPlotLayerId, WellPlotLayerDef> = Object.fromEntries(
	WELL_PLOT_LAYERS.map((l) => [l.id, l])
) as Record<WellPlotLayerId, WellPlotLayerDef>;

export const DEFAULT_LAYER_VALUES: Record<WellPlotLayerId, boolean> = {
	dualDepth: true,
	fptTrack: true,
	rockFlagTrack: true,
	mudGasTrack: true,
	bulkVolTrack: true,
	sp: true,
	spectralGr: true,
	dtc: true,
	fluidInPore: true,
	toc: true,
	mobility: true,
	sxo: true,
	envCorr: true,
	hcCorr: true,
	enhancedLogs: true,
	logBlocking: true,
	cpiUncertainty: true,
	tsOverlay: true,
	contacts: true,
	fptContacts: true,
	coreTies: true,
	coreGhost: true
};

export const WELL_PLOT_PRESETS: readonly WellPlotPresetDef[] = [
	{
		id: 'standard',
		label: 'Standard',
		description: 'Clean interpretation view without correction or upscaling clutter',
		values: {
			dualDepth: true,
			fptTrack: false,
			rockFlagTrack: true,
			mudGasTrack: false,
			bulkVolTrack: true,
			sp: true,
			spectralGr: false,
			dtc: true,
			fluidInPore: true,
			toc: false,
			mobility: false,
			sxo: false,
			envCorr: false,
			hcCorr: false,
			enhancedLogs: false,
			logBlocking: false,
			cpiUncertainty: false,
			tsOverlay: false,
			contacts: true,
			fptContacts: false,
			coreTies: false,
			coreGhost: false
		}
	},
	{
		id: 'qc',
		label: 'QC & Corr',
		description: 'Raw curves with environmental, hydrocarbon, and resolution-enhanced overlays',
		values: {
			dualDepth: true,
			fptTrack: false,
			rockFlagTrack: true,
			mudGasTrack: false,
			bulkVolTrack: false,
			sp: true,
			spectralGr: true,
			dtc: true,
			fluidInPore: false,
			toc: false,
			mobility: false,
			sxo: false,
			envCorr: true,
			hcCorr: true,
			enhancedLogs: true,
			logBlocking: false,
			cpiUncertainty: false,
			tsOverlay: false,
			contacts: false,
			fptContacts: false,
			coreTies: false,
			coreGhost: false
		}
	},
	{
		id: 'pressure',
		label: 'Pressure',
		description: 'FPT pressure track, mobility, fluid contacts, and mud gas',
		values: {
			dualDepth: true,
			fptTrack: true,
			rockFlagTrack: true,
			mudGasTrack: true,
			bulkVolTrack: true,
			sp: false,
			spectralGr: false,
			dtc: false,
			fluidInPore: true,
			toc: false,
			mobility: true,
			sxo: false,
			envCorr: false,
			hcCorr: false,
			enhancedLogs: false,
			logBlocking: false,
			cpiUncertainty: false,
			tsOverlay: false,
			contacts: true,
			fptContacts: true,
			coreTies: false,
			coreGhost: false
		}
	},
	{
		id: 'upscaling',
		label: 'Upscaling',
		description: 'Blocked step-logs, CPI uncertainty envelopes, and Thomas-Stieber overlays for reservoir summary',
		values: {
			dualDepth: true,
			fptTrack: false,
			rockFlagTrack: true,
			mudGasTrack: false,
			bulkVolTrack: true,
			sp: false,
			spectralGr: false,
			dtc: false,
			fluidInPore: true,
			toc: false,
			mobility: false,
			sxo: false,
			envCorr: false,
			hcCorr: false,
			enhancedLogs: false,
			logBlocking: true,
			cpiUncertainty: true,
			tsOverlay: true,
			contacts: true,
			fptContacts: false,
			coreTies: false,
			coreGhost: false
		}
	}
];

const SINGLE_WELL_CONTEXT_LAYERS: Record<string, WellPlotLayerId[]> = {
	ancillary: ['dualDepth', 'contacts', 'fptTrack', 'fptContacts'],
	qaqc: ['envCorr', 'enhancedLogs', 'sp', 'spectralGr', 'dtc'],
	'litho-poro': ['hcCorr', 'fluidInPore', 'tsOverlay', 'dtc', 'sp'],
	perm: ['mobility', 'logBlocking', 'fptTrack', 'fluidInPore'],
	saturation: ['contacts', 'bulkVolTrack', 'sxo', 'mudGasTrack', 'fptContacts', 'fluidInPore', 'logBlocking'],
	ressum: ['cpiUncertainty', 'logBlocking', 'contacts', 'bulkVolTrack', 'tsOverlay', 'fluidInPore'],
	scal: ['coreTies', 'coreGhost', 'bulkVolTrack', 'fluidInPore', 'contacts', 'mobility'],
	toc: ['toc', 'spectralGr', 'dtc', 'envCorr'],
	report: ['contacts', 'bulkVolTrack', 'logBlocking', 'fluidInPore', 'dualDepth']
};

const MULTI_WELL_CONTEXT_LAYERS: Record<string, WellPlotLayerId[]> = {
	inventory: ['dualDepth', 'contacts', 'fptTrack'],
	'batch-evaluation': ['hcCorr', 'envCorr', 'bulkVolTrack', 'fluidInPore', 'contacts'],
	qaqc: ['envCorr', 'enhancedLogs', 'sp', 'dtc'],
	'rock-typing': ['fluidInPore', 'dtc', 'mobility'],
	'perm-transform': ['mobility', 'logBlocking', 'fptTrack'],
	'swirr-corr': ['contacts', 'bulkVolTrack', 'fluidInPore', 'mudGasTrack'],
	shf: ['contacts', 'bulkVolTrack', 'fptContacts', 'fptTrack', 'fluidInPore'],
	'rt-classifier': ['fluidInPore', 'dtc', 'contacts'],
	'ml-training': ['logBlocking', 'dtc', 'envCorr'],
	fpt: ['fptTrack', 'fptContacts', 'mobility', 'contacts'],
	volumetrics: ['logBlocking', 'bulkVolTrack', 'contacts', 'fluidInPore'],
	report: ['contacts', 'bulkVolTrack', 'logBlocking', 'fluidInPore', 'dualDepth']
};

export function getContextLayerIds(
	scope: 'single-well' | 'multi-well',
	singleWellStep: string,
	multiWellStep: string
): WellPlotLayerId[] {
	if (scope === 'multi-well') {
		return MULTI_WELL_CONTEXT_LAYERS[multiWellStep] ?? ['dualDepth', 'contacts'];
	}
	return SINGLE_WELL_CONTEXT_LAYERS[singleWellStep] ?? ['dualDepth', 'contacts'];
}

export function isValidLayerId(value: unknown): value is WellPlotLayerId {
	return typeof value === 'string' && Object.prototype.hasOwnProperty.call(WELL_PLOT_LAYER_MAP, value);
}

export function parsePinnedLayers(raw: string | null | undefined): WellPlotLayerId[] {
	if (!raw) return [];
	try {
		const parsed = JSON.parse(raw);
		if (!Array.isArray(parsed)) return [];
		const out: WellPlotLayerId[] = [];
		const seen = new Set<WellPlotLayerId>();
		for (const item of parsed) {
			if (isValidLayerId(item) && !seen.has(item)) {
				seen.add(item);
				out.push(item);
				if (out.length >= MAX_PINNED_LAYERS) break;
			}
		}
		return out;
	} catch {
		return [];
	}
}

export function togglePinnedLayer(
	pinned: readonly WellPlotLayerId[],
	id: WellPlotLayerId,
	maxPinned = MAX_PINNED_LAYERS
): { pinned: WellPlotLayerId[]; limitReached: boolean } {
	if (pinned.includes(id)) {
		return {
			pinned: pinned.filter((x) => x !== id),
			limitReached: false
		};
	}
	if (pinned.length >= maxPinned) {
		return {
			pinned: [...pinned],
			limitReached: true
		};
	}
	return {
		pinned: [...pinned, id],
		limitReached: false
	};
}

/**
 * Resolves the compact quick-toggle pills rendered directly in the well plot toolbar.
 *
 * - Always renders available user-pinned layers first (in pin order, up to MAX_PINNED_LAYERS).
 * - When fewer than `minAutoSlots` (default 2) pinned layers are currently available on the well,
 *   tops up the strip with context-aware layers for the active workflow step (deduplicated).
 */
export function resolveToolbarQuickToggles(opts: {
	pinned: readonly WellPlotLayerId[];
	available: Partial<Record<WellPlotLayerId, boolean>>;
	scope: 'single-well' | 'multi-well';
	singleWellStep: string;
	multiWellStep: string;
	minAutoSlots?: number;
}): WellPlotQuickToggle[] {
	const minAutoSlots = opts.minAutoSlots ?? DEFAULT_QUICK_TOGGLE_SLOTS;
	const result: WellPlotQuickToggle[] = [];
	const seen = new Set<WellPlotLayerId>();

	for (const id of opts.pinned) {
		if (!opts.available[id] || seen.has(id)) continue;
		seen.add(id);
		result.push({ layer: WELL_PLOT_LAYER_MAP[id], source: 'pinned' });
	}

	if (result.length < minAutoSlots) {
		const contextIds = getContextLayerIds(opts.scope, opts.singleWellStep, opts.multiWellStep);
		for (const id of contextIds) {
			if (result.length >= minAutoSlots) break;
			if (!opts.available[id] || seen.has(id)) continue;
			seen.add(id);
			result.push({ layer: WELL_PLOT_LAYER_MAP[id], source: 'context' });
		}
	}

	return result;
}

export function countLayerStates(
	available: Partial<Record<WellPlotLayerId, boolean>>,
	values: Partial<Record<WellPlotLayerId, boolean>>
): { activeCount: number; availableCount: number } {
	let activeCount = 0;
	let availableCount = 0;
	for (const layer of WELL_PLOT_LAYERS) {
		if (available[layer.id]) {
			availableCount++;
			if (values[layer.id]) activeCount++;
		}
	}
	return { activeCount, availableCount };
}

export function matchActivePreset(
	available: Partial<Record<WellPlotLayerId, boolean>>,
	values: Partial<Record<WellPlotLayerId, boolean>>
): WellPlotPresetId | null {
	const availableLayers = WELL_PLOT_LAYERS.filter((l) => available[l.id]);
	if (availableLayers.length === 0) return null;
	for (const preset of WELL_PLOT_PRESETS) {
		if (availableLayers.every((l) => Boolean(values[l.id]) === preset.values[l.id])) {
			return preset.id;
		}
	}
	return null;
}
