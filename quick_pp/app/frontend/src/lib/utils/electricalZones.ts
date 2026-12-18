import {
	evaluateEmpiricalM,
	isEmpiricalMModel,
	isUnitAContinuousMModel
} from './continuousM.ts';

export interface ElectricalZoneInput {
	zone_name: string;
	a?: number | null;
	m_mode?: string | null;
	m?: number | null;
	m_slope?: number | null;
	m_intercept?: number | null;
	n?: number | null;
	m_source?: string | null;
	n_source?: string | null;
	exponent_basis?: string | null;
	wettability?: string | null;
}

export interface ElectricalZoneSummaryItem {
	zoneName: string;
	a: number;
	mMode: string;
	mP50: number;
	n: number;
	mSource: string | null;
	nSource: string | null;
	exponentBasis: string | null;
	rows: number;
}

export interface ActiveElectricalZonesSummary {
	zones: ElectricalZoneSummaryItem[];
	matchedRows: number;
	fallbackRows: number;
	totalRows: number;
	untaggedZones: string[];
	allCovered: boolean;
}

export interface ElectricalParameterProvenance {
	value:
		| number
		| {
				zones: Record<string, number>;
				fallback?: { rows: number; mode: string; value?: number };
			};
	origin: string;
}

export function buildElectricalParameterProvenance(opts: {
	summary: ActiveElectricalZonesSummary;
	defaultA: number;
	defaultM: number;
	defaultN: number;
	useZoneElectrical: boolean;
	applyContinuousM: boolean;
	fallbackMode: 'auto' | 'constant' | 'correlation';
	continuousMModel: string;
}): {
	a: ElectricalParameterProvenance;
	m: ElectricalParameterProvenance;
	n: ElectricalParameterProvenance;
} {
	const {
		summary,
		defaultA,
		defaultM,
		defaultN,
		useZoneElectrical,
		applyContinuousM,
		fallbackMode,
		continuousMModel
	} = opts;
	const zones = useZoneElectrical && summary.matchedRows > 0 ? summary.zones : [];
	const fallbackUsesCorrelation =
		fallbackMode === 'correlation' || (fallbackMode === 'auto' && applyContinuousM);
	const resolve = (
		parameter: 'a' | 'm' | 'n',
		defaultValue: number,
		valueForZone: (zone: ElectricalZoneSummaryItem) => number
	): ElectricalParameterProvenance => {
		if (zones.length === 0) {
			return {
				value: defaultValue,
				origin: parameter === 'm' && fallbackUsesCorrelation ? 'calibrated' : 'user'
			};
		}

		const fallbackValue =
			parameter === 'a' ? defaultA : parameter === 'n' ? defaultN : defaultM;
		const fallback =
			summary.fallbackRows > 0
				? {
						rows: summary.fallbackRows,
						mode:
							parameter === 'm' && fallbackUsesCorrelation
								? continuousMModel
								: 'constant',
						...(!(parameter === 'm' && fallbackUsesCorrelation)
							? { value: fallbackValue }
							: {})
					}
				: undefined;

		return {
			value: {
				zones: Object.fromEntries(zones.map((zone) => [zone.zoneName, valueForZone(zone)])),
				...(fallback ? { fallback } : {})
			},
			origin: fallback ? 'electrical_zone + fallback' : 'electrical_zone'
		};
	};

	return {
		a: resolve('a', defaultA, (zone) => zone.a),
		m: resolve('m', defaultM, (zone) => zone.mP50),
		n: resolve('n', defaultN, (zone) => zone.n)
	};
}

export function exponentAxisRange(
	values: readonly number[],
	defaultRange: readonly [number, number],
	minimum = 0
): [number, number] {
	const finiteValues = values.filter(Number.isFinite);
	if (finiteValues.length === 0) return [defaultRange[0], defaultRange[1]];

	const low = Math.min(...finiteValues);
	const high = Math.max(...finiteValues);
	const padding = Math.max((high - low) * 0.15, 0.05);
	let rangeLow = low - padding;
	let rangeHigh = high + padding;
	if (rangeHigh - rangeLow < 0.4) {
		const midpoint = 0.5 * (rangeLow + rangeHigh);
		rangeLow = midpoint - 0.2;
		rangeHigh = midpoint + 0.2;
	}

	return [
		Math.max(minimum, Math.floor(rangeLow * 10) / 10),
		Math.ceil(rangeHigh * 10) / 10
	];
}

export function hasElectricalZoneValues(ez: ElectricalZoneInput | null | undefined): boolean {
	if (!ez) return false;
	return (
		(ez.a != null && Number.isFinite(ez.a)) ||
		Boolean(ez.m_mode && ez.m_mode.trim()) ||
		(ez.m != null && Number.isFinite(ez.m)) ||
		(ez.m_slope != null && Number.isFinite(ez.m_slope) && ez.m_intercept != null && Number.isFinite(ez.m_intercept)) ||
		(ez.n != null && Number.isFinite(ez.n))
	);
}

/**
 * Summarize how project-level Electrical Zones cover the visible depth samples of a well,
 * mirroring activeFluidSystemsSummary in InspectorSaturation.
 */
export function summarizeActiveElectricalZones(opts: {
	indices: readonly number[];
	depths: readonly number[];
	phit: readonly number[];
	phis?: readonly number[];
	phiVug?: readonly number[];
	electricalZones: readonly ElectricalZoneInput[];
	resolveZoneAtDepth: (depthM: number) => string;
	defaultA: number;
	defaultM: number;
	defaultN: number;
	applyContinuousM: boolean;
	continuousMModel: string;
	fallbackMode: 'auto' | 'constant' | 'correlation';
	waterSalinity?: number;
	useZoneElectrical?: boolean;
}): ActiveElectricalZonesSummary {
	const {
		indices,
		depths,
		phit,
		phis,
		phiVug,
		electricalZones,
		resolveZoneAtDepth,
		defaultA,
		defaultM,
		defaultN,
		applyContinuousM,
		continuousMModel,
		fallbackMode,
		waterSalinity = 35000,
		useZoneElectrical = true
	} = opts;

	const byKey = new Map<string, ElectricalZoneInput>();
	if (useZoneElectrical) {
		for (const ez of electricalZones ?? []) {
			const k = String(ez.zone_name ?? '').trim().toLowerCase();
			if (k && hasElectricalZoneValues(ez)) {
				byKey.set(k, ez);
			}
		}
	}

	const fbUsesCorr =
		fallbackMode === 'correlation' || (fallbackMode === 'auto' && applyContinuousM);
	const fbMode = fbUsesCorr ? continuousMModel || 'calibrated' : 'constant';

	const groups = new Map<
		string,
		{
			zoneName: string;
			a: number;
			mMode: string;
			n: number;
			mSource: string | null;
			nSource: string | null;
			exponentBasis: string | null;
			rows: number;
			mVals: number[];
		}
	>();
	const untaggedSet = new Set<string>();
	let matchedRows = 0;
	let fallbackRows = 0;

	for (const idx of indices) {
		const d = depths[idx];
		if (!Number.isFinite(d)) continue;
		const zName = String(resolveZoneAtDepth(d) ?? '').trim();
		const zKey = zName.toLowerCase();
		const cfg = zKey ? byKey.get(zKey) : undefined;
		if (!cfg) {
			fallbackRows++;
			if (zName) untaggedSet.add(zName);
			continue;
		}
		matchedRows++;
		const effMode = (
			cfg.m_mode?.trim() ||
			(cfg.m_slope != null && cfg.m_intercept != null
				? 'calibrated'
				: cfg.m != null
					? 'constant'
					: fbMode)
		).toLowerCase();
		const baseM = cfg.m != null && Number.isFinite(cfg.m) ? cfg.m : defaultM;
		const phi = phit[idx];
		let mSample = baseM;
		if (effMode === 'calibrated') {
			const sl = cfg.m_slope != null && Number.isFinite(cfg.m_slope) ? cfg.m_slope : 0;
			const ic =
				cfg.m_intercept != null && Number.isFinite(cfg.m_intercept) ? cfg.m_intercept : baseM;
			mSample = Number.isFinite(phi) ? Math.max(1.0, Math.min(3.5, sl * phi + ic)) : baseM;
		} else if (isEmpiricalMModel(effMode) && Number.isFinite(phi) && phi > 0) {
			mSample = evaluateEmpiricalM(effMode, phi, waterSalinity, 1.0, 3.5, {
				phis: phis?.[idx],
				phiVug: phiVug?.[idx],
				defaultM: baseM
			});
		}

		const effA = isUnitAContinuousMModel(effMode)
			? 1.0
			: cfg.a != null && Number.isFinite(cfg.a) && cfg.a > 0
				? cfg.a
				: defaultA;
		const effN = cfg.n != null && Number.isFinite(cfg.n) && cfg.n > 0 ? cfg.n : defaultN;

		let entry = groups.get(zKey);
		if (!entry) {
			entry = {
				zoneName: cfg.zone_name || zName,
				a: effA,
				mMode: effMode,
				n: effN,
				mSource: cfg.m_source ?? null,
				nSource: cfg.n_source ?? null,
				exponentBasis: cfg.exponent_basis ?? null,
				rows: 0,
				mVals: []
			};
			groups.set(zKey, entry);
		}
		entry.rows++;
		entry.mVals.push(mSample);
	}

	const med = (arr: number[]) => {
		if (!arr.length) return defaultM;
		const s = [...arr].sort((a, b) => a - b);
		const mid = Math.floor(s.length / 2);
		return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
	};

	const zones: ElectricalZoneSummaryItem[] = [...groups.values()].map((g) => ({
		zoneName: g.zoneName,
		a: Number(g.a.toFixed(2)),
		mMode: g.mMode,
		mP50: Number(med(g.mVals).toFixed(2)),
		n: Number(g.n.toFixed(2)),
		mSource: g.mSource,
		nSource: g.nSource,
		exponentBasis: g.exponentBasis,
		rows: g.rows
	}));

	return {
		zones,
		matchedRows,
		fallbackRows,
		totalRows: matchedRows + fallbackRows,
		untaggedZones: [...untaggedSet],
		allCovered: matchedRows > 0 && fallbackRows === 0
	};
}
