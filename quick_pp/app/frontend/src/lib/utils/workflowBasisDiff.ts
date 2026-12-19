export type DiffStatus = 'same' | 'changed' | 'added' | 'removed' | 'both_not_run';

export interface ParamDiffEntry {
	key: string;
	before: string;
	after: string;
	unit: string;
}

export interface RunLike {
	method?: string | null;
	params_resolved?: Record<string, unknown> | null;
	params_used?: Record<string, unknown> | null;
	units?: Record<string, string> | null;
	inputs_used?: Array<Record<string, unknown>> | null;
	ts_utc?: string | null;
	run_id?: string | null;
}

export interface StageDiffResult {
	diffStatus: DiffStatus;
	hasDiff: boolean;
	modelChanged: boolean;
	primaryModel: string;
	secondaryModel: string;
	paramDiffs: ParamDiffEntry[];
	inputTiersChanged: boolean;
	primaryTiers: string[];
	secondaryTiers: string[];
	originChanged: boolean;
	primaryOrigin: string | null;
	secondaryOrigin: string | null;
}

const IGNORED_PARAM_KEYS = new Set([
	'method',
	'zone_params',
	'zone_overrides',
	'electrical_zones',
	'by_zone',
	'per_zone',
	'fluid_systems',
	'curve_mapping',
	'well_name',
	'project_id',
	'persist'
]);

/**
 * Unwrap provenance parameter envelopes shaped as `{ value: ..., origin: ... }`.
 * Returns plain scalar values as-is.
 */
export function unwrapParamEntry(val: unknown): { value: unknown; origin: string | null } {
	if (val && typeof val === 'object' && !Array.isArray(val) && 'value' in val) {
		const rec = val as Record<string, unknown>;
		return {
			value: rec.value,
			origin: typeof rec.origin === 'string' && rec.origin.trim() ? rec.origin.trim() : null
		};
	}
	return { value: val, origin: null };
}

function extractModel(run: RunLike | null | undefined): string {
	if (!run) return '—';
	if (typeof run.method === 'string' && run.method.trim()) return run.method.trim();
	const params = (run.params_resolved ?? run.params_used ?? null) as Record<string, unknown> | null;
	if (params && typeof params.method === 'string' && params.method.trim()) {
		return params.method.trim();
	}
	const wrappedMethod = params ? unwrapParamEntry(params.method).value : null;
	if (typeof wrappedMethod === 'string' && wrappedMethod.trim()) {
		return wrappedMethod.trim();
	}
	const wrappedModel = params ? unwrapParamEntry(params.model).value : null;
	if (typeof wrappedModel === 'string' && wrappedModel.trim()) {
		return wrappedModel.trim();
	}
	return '—';
}

function formatScalar(val: unknown): string {
	if (val === null || val === undefined) return '—';
	if (typeof val === 'number') {
		if (!Number.isFinite(val)) return '—';
		const rounded = Number(val.toPrecision(6));
		return String(rounded);
	}
	if (typeof val === 'boolean') return val ? 'true' : 'false';
	if (typeof val === 'string') return val.trim() || '—';
	try {
		return JSON.stringify(val);
	} catch {
		return String(val);
	}
}

function normalizeForCompare(val: unknown): string {
	if (val === null || val === undefined) return '__NULL__';
	if (typeof val === 'number') {
		if (!Number.isFinite(val)) return '__NULL__';
		return String(Number(val.toPrecision(6)));
	}
	return formatScalar(val);
}

function extractTiers(run: RunLike | null | undefined): string[] {
	if (!run || !Array.isArray(run.inputs_used)) return [];
	const seen = new Set<string>();
	const tiers: string[] = [];
	for (const item of run.inputs_used) {
		if (!item || typeof item !== 'object') continue;
		const tier = typeof item.tier === 'string' ? item.tier.trim() : '';
		if (tier && tier !== 'unknown' && !seen.has(tier)) {
			seen.add(tier);
			tiers.push(tier);
		}
	}
	return tiers.sort();
}

export function diffRuns(
	primaryRun: RunLike | null | undefined,
	secondaryRun: RunLike | null | undefined,
	options?: {
		primaryOrigin?: string | null;
		secondaryOrigin?: string | null;
		primaryTiers?: string[] | null;
		secondaryTiers?: string[] | null;
	}
): StageDiffResult {
	const primaryModel = extractModel(primaryRun);
	const secondaryModel = extractModel(secondaryRun);
	const primaryOrigin = options?.primaryOrigin ?? null;
	const secondaryOrigin = options?.secondaryOrigin ?? null;
	const primaryTiers = [...(options?.primaryTiers ?? extractTiers(primaryRun))].sort();
	const secondaryTiers = [...(options?.secondaryTiers ?? extractTiers(secondaryRun))].sort();

	if (!primaryRun && !secondaryRun) {
		return {
			diffStatus: 'both_not_run',
			hasDiff: false,
			modelChanged: false,
			primaryModel,
			secondaryModel,
			paramDiffs: [],
			inputTiersChanged: false,
			primaryTiers,
			secondaryTiers,
			originChanged: false,
			primaryOrigin,
			secondaryOrigin
		};
	}

	if (primaryRun && !secondaryRun) {
		return {
			diffStatus: 'added',
			hasDiff: true,
			modelChanged: false,
			primaryModel,
			secondaryModel,
			paramDiffs: [],
			inputTiersChanged: false,
			primaryTiers,
			secondaryTiers,
			originChanged: false,
			primaryOrigin,
			secondaryOrigin
		};
	}

	if (!primaryRun && secondaryRun) {
		return {
			diffStatus: 'removed',
			hasDiff: true,
			modelChanged: false,
			primaryModel,
			secondaryModel,
			paramDiffs: [],
			inputTiersChanged: false,
			primaryTiers,
			secondaryTiers,
			originChanged: false,
			primaryOrigin,
			secondaryOrigin
		};
	}

	const modelChanged = primaryModel !== secondaryModel;
	const pParams = ((primaryRun?.params_resolved ?? primaryRun?.params_used) || {}) as Record<
		string,
		unknown
	>;
	const sParams = ((secondaryRun?.params_resolved ?? secondaryRun?.params_used) || {}) as Record<
		string,
		unknown
	>;
	const pUnits = (primaryRun?.units ?? {}) as Record<string, string>;
	const sUnits = (secondaryRun?.units ?? {}) as Record<string, string>;

	const keys = Array.from(new Set([...Object.keys(pParams), ...Object.keys(sParams)])).sort();
	const paramDiffs: ParamDiffEntry[] = [];
	for (const key of keys) {
		if (IGNORED_PARAM_KEYS.has(key)) continue;
		const pVal = unwrapParamEntry(pParams[key]).value;
		const sVal = unwrapParamEntry(sParams[key]).value;
		if (typeof pVal === 'object' && pVal !== null) continue;
		if (typeof sVal === 'object' && sVal !== null) continue;
		if (normalizeForCompare(pVal) !== normalizeForCompare(sVal)) {
			paramDiffs.push({
				key,
				before: formatScalar(sVal),
				after: formatScalar(pVal),
				unit: pUnits[key] || sUnits[key] || ''
			});
		}
	}

	const inputTiersChanged = primaryTiers.join(',') !== secondaryTiers.join(',');
	const originChanged =
		primaryOrigin !== null && secondaryOrigin !== null && primaryOrigin !== secondaryOrigin;

	const hasDiff = modelChanged || paramDiffs.length > 0 || inputTiersChanged || originChanged;
	return {
		diffStatus: hasDiff ? 'changed' : 'same',
		hasDiff,
		modelChanged,
		primaryModel,
		secondaryModel,
		paramDiffs,
		inputTiersChanged,
		primaryTiers,
		secondaryTiers,
		originChanged,
		primaryOrigin,
		secondaryOrigin
	};
}
